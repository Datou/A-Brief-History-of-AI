"""Our sensor logs -> upstream Open Reality View log API. No simulator sidecars.

Original ego is right/ahead/up; upstream AV2 ego is forward/left/up. World0
stays in our coordinates. Boxes are causal sensor proposals, NOT dataset GT.
"""
import os
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'unified'))
from causal_data import CausalClip,matrix

A=np.array([[0.,1.,0.,0.],[-1.,0.,0.,0.],[0.,0.,1.,0.],[0.,0.,0.,1.]])
CAMERAS=('ring_front_center','ring_front_right','ring_side_right','ring_rear_right','ring_rear_left','ring_front_left')

def load_stream(path,pose_path=None):
    stable=os.environ.get('ORV_STABLE_OBJECTS')=='1'
    fragments=os.environ.get('ORV_MERGE_FRAGMENTS')=='1'
    if pose_path is None:
        assert os.environ.get('ORV_PREFIX_TRACKS')!='1','Prefix tracks require an endpoint pose prefix'
        return CausalClip(path,stable_objects=stable,merge_fragments=fragments)
    z=np.load(pose_path);meta=json.loads(str(z['metadata']))
    assert Path(meta['clip']).resolve()==Path(path).resolve() and meta['endpoint_only']
    n=meta['input_max_frame']+1;assert len(z['poses'])==n
    idx=json.loads((Path(path)/'index.json').read_text(encoding='utf8'));idx['frames']=idx['frames'][:n]
    assert hashlib.sha256(json.dumps(idx,sort_keys=True).encode()).hexdigest()==meta['prefix_index_sha256'],'Input prefix changed since pose estimation'
    det=json.loads((Path(path)/'autolabel.json').read_text(encoding='utf8'))['detections'][:n]
    stream=CausalClip(path,index=idx,detections=det,pose_prefix=z['poses'],stable_objects=stable,merge_fragments=fragments)
    if os.environ.get('ORV_PREFIX_TRACKS')=='1':
        refine_prefix_tracks(stream)
    return stream


def refine_prefix_tracks(stream):
    """Revise ownership/poses using only this endpoint's sensor prefix.

    This is not an earlier streaming prediction. No full-clip tracks or audit
    files are read. One canonical frame is shared by all observations of a track.
    """
    from track import build_tracks,boxes_at,link_tracks
    n=len(stream.index['frames']);times=np.array([f['t'] for f in stream.index['frames']])
    dt=float(np.median(np.diff(times)));assert np.allclose(np.diff(times),dt,atol=1e-5)
    poses=stream.pose_prefix;assert poses is not None and len(poses)==n
    tracks=link_tracks(build_tracks(stream.detections[:n],poses,dt,stream.clip.lidar['mountAhead']))
    states=[]
    for f in range(n):
        actors=[]
        for t,x,y,yaw in boxes_at(tracks,f):
            k=f-t['frames'][0];velocity=np.zeros(2)
            if t['moving'] and len(t['frames'])>1:
                a=max(0,k-1);b=min(len(t['frames'])-1,k+1)
                velocity=(np.array([t['x'][b],t['y'][b]])-[t['x'][a],t['y'][a]])/((b-a)*dt)
            actors.append(dict(id=t['id'],kind={'vehicle':2,'motorcycle':3,'pedestrian':4}[t['cls']],
                dims=np.array([t['l'],t['w'],t['h']],np.float32),transform=matrix(x,y,yaw),
                poses={},velocity=velocity,last_seen=f,reliable=True))
        states.append(dict(pose=poses[f].copy(),actors=actors))
    stream.states=states


class SensorLog:
    def __init__(self,path,cameras=None):
        self.stream=load_stream(path,os.environ.get('ORV_PREFIX_POSES'));self.log_id=Path(path).name;self.cameras=CAMERAS
        self.ts=np.array([round(f['t']*1e9) for f in self.stream.index['frames']],dtype=np.int64)
        self.cam_ts={c:self.ts for c in self.cameras};self.lidar_ts=self.ts
        self.calib={c:SimpleNamespace(K=self.stream.K.copy(),dist=np.zeros(3),width=self.stream.clip.calib[k]['w'],height=self.stream.clip.calib[k]['h'],
            T_ego_cam=A@np.vstack([self.stream.clip.calib[k]['c2e'],[0,0,0,1]])) for k,c in enumerate(self.cameras)}
        self.ego_poses=SimpleNamespace(interp=self.pose)
        self._annotations=None
        self.reads=[]

    def frame(self,ts):
        i=int(np.searchsorted(self.ts,ts));assert i<len(self.ts) and self.ts[i]==ts
        return i

    def pose(self,ts,horizon_ns=None):
        assert horizon_ns is None or ts<=horizon_ns
        i=self.frame(ts);return matrix(*self.stream.state(i)['pose'])@A.T

    @property
    def annotations(self):
        # Default rows are streaming snapshots. Optional prefix refinement is
        # endpoint-only; full-clip offline track caches are never consumed.
        if self._annotations is None:
            rows=[]
            for f,ts in enumerate(self.ts):
                state=self.stream.state(f);inv=np.linalg.inv(self.pose(ts))
                for actor in state['actors']:
                    T=actor['transform'].copy();T[2,3]+=actor['dims'][2]/2
                    local=inv@T;q=Rotation.from_matrix(local[:3,:3]).as_quat()
                    rows.append(dict(timestamp_ns=ts,track_uuid=f"sensor-{actor['id']}",
                        category={2:'REGULAR_VEHICLE',3:'MOTORCYCLE',4:'PEDESTRIAN'}[actor['kind']],
                        tx_m=local[0,3],ty_m=local[1,3],tz_m=local[2,3],qw=q[3],qx=q[0],qy=q[1],qz=q[2],
                        length_m=actor['dims'][0],width_m=actor['dims'][1],height_m=actor['dims'][2]))
            self._annotations=pd.DataFrame(rows,columns=['timestamp_ns','track_uuid','category','tx_m','ty_m','tz_m','qw','qx','qy','qz','length_m','width_m','height_m'])
        return self._annotations

    def read_image(self,cam,ts,scale=1):
        f=self.frame(ts);k=self.cameras.index(cam);self.reads.append(('RGB',int(ts)))
        image=cv2.imread(self.stream.clip.image_path(f,k));assert image is not None
        if scale!=1:image=cv2.resize(image,(image.shape[1]//scale,image.shape[0]//scale))
        return cv2.cvtColor(image,cv2.COLOR_BGR2RGB)

    def scaled_K(self,cam,width,height):
        cal=self.calib[cam];K=cal.K.copy();K[0]*=width/cal.width;K[1]*=height/cal.height;return K

    def read_lidar(self,ts):
        self.reads.append(('LiDAR',int(ts)));points=self.stream.clip.points(self.frame(ts))[:,:3]@A[:3,:3].T
        return pd.DataFrame(points,columns=['x','y','z'])

