"""Replay a prefix in an anonymous directory, including fresh BEV and depth inference."""
import json
import shutil
import sys
import tempfile
from pathlib import Path
import cv2
import torch
import numpy as np
import prior_infer as infer
import geometry640_sensors as sensors
from prior_features import predictor
from prior_split import BASE,TEST,FRAMES,YAWS


def check(use_cache=False):
    name,t=TEST[1],FRAMES[0]
    src=BASE/'logs'/name
    idx=json.loads((src/'index.json').read_text())
    prefix={k:idx[k] for k in ['calib','lidar','hz']}
    prefix['frames']=idx['frames'][:t+1]
    checks=[]
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        dst=root/'logs'/'anonymous'
        (dst/'images').mkdir(parents=True)
        (dst/'index.json').write_text(json.dumps(prefix))
        size=2*idx['lidar']['channels']*idx['lidar']['azimuths']*(t+1)
        with (src/'ranges.bin').open('rb') as f:
            (dst/'ranges.bin').write_bytes(f.read(size))
        for r in prefix['frames']:
            assert set(r)=={'t','can','imgs'} and set(r['can'])=={'speed','yawRate'}
            for p in r['imgs']:
                shutil.copyfile(src/p,dst/p)
        sensors.LOGS=dst.parent
        sensors.CASES={'anonymous':(t,)}
        if use_cache:
            cache=root/'cache'/'anonymous'
            cache.mkdir(parents=True)
            for file in ([f'det-{i}.json' for i in range(t+1)]+
                         [f'inverse-{i}.npy' for i in sensors.history(t)]):
                shutil.copyfile(BASE/'cache'/name/file,cache/file)
        else:
            sys.argv=[sys.argv[0],'--work',str(root/'cache')]
            sensors.main()
        infer.BASE=root
        torch.set_num_threads(1)
        cv2.setNumThreads(2)
        infer.run('anonymous',t,predictor('car'),predictor('roof'))
        for yaw in YAWS:
            before=BASE/'results'/f'{name}-f{t}-yaw{yaw}'
            after=infer.result('anonymous',t,yaw)
            for label in infer.VARIANTS:
                a,b=[cv2.imread(str(d/(label+'.png'))) for d in [before,after]]
                with np.load(before/(label+'.npz')) as x,np.load(after/(label+'.npz')) as y:
                    checks.append(dict(yaw=yaw,label=label,rgb=int(np.count_nonzero(a!=b)),
                          owner=int(np.count_nonzero(x['owner']!=y['owner'])),
                          depth=int(np.count_nonzero(x['depth']!=y['depth']))))
    report=dict(clip=name,t=t,cached=use_cache,checks=checks)
    print(report)
    (BASE/('isolation-cache.json' if use_cache else 'isolation.json')).write_text(json.dumps(report,indent=2))
    assert all(r['rgb']==r['owner']==r['depth']==0 for r in checks)


if __name__=='__main__':
    check('--cached' in sys.argv)
