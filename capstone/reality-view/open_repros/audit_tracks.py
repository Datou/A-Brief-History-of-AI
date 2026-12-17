"""Evaluation only. Simulator audit is never passed to the tracker."""
import argparse
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0,str(Path(__file__).parent))
from sensor_log import load_stream

ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);ap.add_argument('--out',default='track-audit-20261212.json');args=ap.parse_args();root=Path(args.root);result=[]
for short,clip,kind in [('town','te-9506-town','clips-v1'),('queue','tr-queue-10300-city','coverage-v2')]:
    original=Path('E:/reality-data')/kind/clip
    if kind=='clips-v1':audit=json.loads((original/'_audit_labels.json').read_text(encoding='utf8'))['frames']
    else:
        data=json.loads((original/'_coverage.json').read_text());audit=[dict(ego=f['ego'],traffic=f['vehicles']) for f in data['frames']]
    base=audit[0]['ego'];h=base['heading'];c,s=np.cos(h),np.sin(h)
    for mode in ('baseline','continuous_axis','joined_fragments','prefix_tracks'):
        stable=mode in ('continuous_axis','joined_fragments')
        os.environ['ORV_STABLE_OBJECTS']='1' if stable else '0'
        os.environ['ORV_MERGE_FRAGMENTS']='1' if mode=='joined_fragments' else '0'
        os.environ['ORV_PREFIX_TRACKS']='1' if mode=='prefix_tracks' else '0'
        stream=load_stream(Path('E:/reality-data/rgb-reviewed-20261207')/clip,root/f'poses/{short}-prefix69.npz')
        distances=[];angles=[];ious=[];switches=0;matches=0;last={};local_frames={};pi_flips=0;switch_events=[]
        for f in range(70):
            state=stream.state(f);pred=[a for a in state['actors'] if a['kind']==2];truth=[]
            for a in pred:
                angle=np.arctan2(a['transform'][1,0],a['transform'][0,0]);old=local_frames.get(a['id'])
                if old and f-old[0]==1:
                    jump=abs(np.arctan2(np.sin(angle-old[1]),np.cos(angle-old[1])))
                    pi_flips+=int(jump>np.radians(135))
                local_frames[a['id']]=(f,angle)
            for v in audit[f]['traffic']:
                if v.get('type',v.get('cls'))=='motorcycle':continue
                dx,dz=v['x']-base['x'],v['z']-base['z'];p=np.array([c*dx+s*dz,s*dx-c*dz])
                if np.linalg.norm(p-state['pose'][:2])>stream.clip.lidar['range']:continue
                truth.append((v,p,np.pi/2+h-v['heading']))
            if not pred or not truth:continue
            cost=np.array([[np.linalg.norm(a['transform'][:2,3]-p) for v,p,yaw in truth] for a in pred])
            aa,bb=linear_sum_assignment(cost)
            for i,j in zip(aa,bb):
                if cost[i,j]>3:continue
                a=pred[i];v,p,yaw=truth[j];matches+=1;distances.append(float(cost[i,j]))
                pyaw=np.arctan2(a['transform'][1,0],a['transform'][0,0]);delta=pyaw-yaw
                angles.append(float(abs(np.degrees(.5*np.arctan2(np.sin(2*delta),np.cos(2*delta))))))
                old=last.get(v['id']);switched=bool(old and f-old[0]<=4 and old[1]!=a['id']);switches+=switched
                if switched:switch_events.append(dict(frame=f,truth_id=v['id'],previous_sensor_id=old[1],sensor_id=a['id'],centre_error_m=float(cost[i,j])))
                last[v['id']]=(f,a['id'])
                A=(tuple(map(float,a['transform'][:2,3])),tuple(map(float,a['dims'][:2])),float(np.degrees(pyaw)))
                B=(tuple(map(float,p)),(float(v['depth']),float(v['width'])),float(np.degrees(yaw)))
                _,poly=cv2.rotatedRectangleIntersection(A,B);area=0 if poly is None else cv2.contourArea(poly)
                ious.append(float(area/(np.prod(A[1])+np.prod(B[1])-area)))
        row=dict(clip=clip,mode=mode,matched_observations=matches,id_switches=switches,switch_events=switch_events,canonical_pi_flips=pi_flips,
            median_centre_error_m=float(np.median(distances)),median_axis_error_deg=float(np.median(angles)),mean_box_iou=float(np.mean(ious)))
        result.append(row);print(row,flush=True)
(root/args.out).write_text(json.dumps(dict(evaluation_only=True,rows=result,
    caveat='GT within LiDAR range, matched centres within 3m; occlusion not modelled, not whole-dataset detection accuracy.'),indent=2))
