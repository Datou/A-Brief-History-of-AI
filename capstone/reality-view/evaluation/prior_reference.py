"""Offline renderer only. No simulation metadata is handed to the shape models."""
import json
import argparse
from pathlib import Path
import subprocess
import numpy as np
from prior_split import TRAIN, TEST, BASE, FRAMES, YAWS, anchors
from geometry640_reference import ego, visibility, orbit_camera, LOGS


def replay(name,yaw,port,*,camera=None,output=None,extra_root=None,indices=FRAMES):
    train=name in TRAIN
    base=BASE if extra_root is None else extra_root
    assert train or name in TEST or (extra_root is not None and output is not None)
    path=(LOGS if train else base/'logs')/name
    idx=json.loads((path/'index.json').read_text())
    src=(Path('E:/reality-data/coverage-v2') if train else base/'logs')/name
    cov=json.loads((src/'_coverage.json').read_text())
    policy=cov['catalog']['policy']
    if 'roles' not in policy:
        policy['roles']=[dict(mode='pass') for _ in policy['models']]
    frames=[dict(idx=f['idx'], t=f['t'], ego=f['ego'], pedestrians=None,
                 traffic=[dict(v,type=v['cls']) for v in f['vehicles']]) for f in cov['frames']]
    if train:
        P=np.diag([1.,-1.,-1.,1.])
        P[2,3]=43
        K=np.array([[475.,0,320],[0,475.,240],[0,0,1]])
        width,height=640,480
        folder=BASE/'supervision'/name
        times=anchors(len(frames))
    else:
        P,K,_=orbit_camera(yaw) if camera is None else camera
        width,height=640,360
        folder=(BASE/'reference' if output is None else output)/name/str(yaw)
        times=indices
    folder.mkdir(parents=True,exist_ok=True)
    items=[]
    for t in times:
        assert frames[t]['idx']==t and abs(idx['frames'][t]['t']-frames[t]['t'])<1e-5
        query=np.linalg.inv(ego(frames[0]['ego']))@ego(frames[t]['ego'])@P
        items.append(dict(frame=t,t=frames[t]['t'],audit=frames[t],previous_audit=frames[t-1],
                          c2world0=query.tolist()))
    plan=dict(evaluation_only=True,trace_source_labels=True,trace_instances=True,clip=name,
              policy=policy,seed=idx['seed'],type=idx['type'],clipSec=idx['clipSec'],
              initial_ego=frames[0]['ego'],ego_samples=[a['ego'] for a in frames],hz=idx['hz'],
              first_t=frames[0]['t'],width=width,height=height,K=K.tolist(),frames=items,
              calib=idx['calib'] if not train and yaw==0 else [])
    fp=folder/'plan.json'
    fp.write_text(json.dumps(plan))
    if not (folder/'render-checks.json').exists():
        subprocess.run(['node',str(Path(__file__).with_name('render_ego_probe.mjs')),
                        f'--port={port}',f'--plan={fp}',f'--out={folder}'],check=True,
                       stdout=subprocess.DEVNULL)
    checks=json.loads((folder/'render-checks.json').read_text())['checks']
    assert [c['frame'] for c in checks]==list(times)
    assert all(max(c['pose_max_error'],c['intrinsic_max_error'])<1e-5 for c in checks)
    print(name,yaw,len(checks),flush=True)
    if not train:
        return [dict(clip=name,yaw=yaw,**visibility(folder,folder,f'{t:05d}')) for t in times]


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--test',action='store_true')
    ap.add_argument('--port',type=int,default=5173)
    args=ap.parse_args()
    if args.test:
        assert (BASE/'predictions.json').exists()
        rows=[r for name in TEST for yaw in YAWS for r in replay(name,yaw,args.port)]
        (BASE/'reference/visibility.json').write_text(json.dumps(rows,indent=2))
    else:
        for name in TRAIN:
            replay(name,None,args.port)
