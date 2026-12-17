"""Sensor-only pose graph of an input PREFIX; no audit, no full-clip pose cache.

The poses may revise earlier context poses using the last input frame. They are
valid for reconstruction AT that endpoint, not streaming outputs before it.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ['OMP_NUM_THREADS']='4';os.environ['OPENBLAS_NUM_THREADS']='4'
import numpy as np

ap=argparse.ArgumentParser();ap.add_argument('--clip',required=True);ap.add_argument('--endpoint',type=int,required=True);ap.add_argument('--out',required=True)
args=ap.parse_args();sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'autolabel'))
from clip import Clip
from posegraph import pose_graph
clip=Clip(args.clip);n=args.endpoint+1;assert 2<=n<=clip.n
clip.n=n;clip.idx=dict(clip.idx);clip.idx['frames']=clip.idx['frames'][:n]
detections=json.loads((Path(args.clip)/'autolabel.json').read_text(encoding='utf8'))['detections'][:n]
def exclude(i,points):
    mask=np.zeros(len(points),bool)
    for d in detections[i]:
        if d['cls'] not in ('vehicle','motorcycle','pedestrian'):continue
        xy=points[:,:2]-[d['x'],d['y']];c,s=np.cos(d['yaw']),np.sin(d['yaw'])
        x=xy[:,0]*c+xy[:,1]*s;y=-xy[:,0]*s+xy[:,1]*c
        mask|=(abs(x)<d['l']/2+.5)&(abs(y)<d['w']/2+.5)&(points[:,2]<d['h']+.5)
    return mask
t=time.perf_counter();poses,can,info=pose_graph(clip,exclude=exclude,verbose=True)
assert poses.shape==(n,3) and np.isfinite(poses).all()
out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True)
meta=dict(clip=str(Path(args.clip).resolve()),input_max_frame=args.endpoint,endpoint_only=True,
    method='existing sensor-only posegraph on prefix, moving detections excluded from odometry only',
    seconds=time.perf_counter()-t,posegraph=info,
    prefix_index_sha256=hashlib.sha256(json.dumps(clip.idx,sort_keys=True).encode()).hexdigest())
np.savez(out,poses=poses,can=can,metadata=json.dumps(meta))
out.with_suffix('.json').write_text(json.dumps(meta,indent=2));print(meta,flush=True)
