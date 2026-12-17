"""Additional controlled-pass validation. Freeze prediction arrays before replay."""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from check_static import DEST, variants, load_frozen, report, refresh_viewer
from check_road_visibility import LOGS, RUN, CausalClip, future_transforms, camera, render, to_np
from oracle_gaussians import source_view, geometry, visibility, gpu, read
from oracle_capture import HERE

# First and last distinct validation anchors. No training-clip scores mixed in.
CASES={'tr-10207-city':(24,75),'tr-10206-town':(17,75)}


def predict(model,clip,anchors):
    stream=CausalClip(LOGS/clip)
    P,K,spec=camera()
    queries={}
    for f in anchors:
        data,scenes=variants(model,stream,f,f%6)
        d=DEST/f'{clip}-f{f}'
        d.mkdir(exist_ok=True,parents=True)
        for t in (f+1,f+4):
            ego,transforms=future_transforms(data,(t-f)*data['dt'])
            future=dict(data,K=gpu(K),width=640,height=360,transform=transforms)
            C=ego@gpu(P)
            queries[t]=C.tolist()
            for mode,g in scenes.items():
                rgb,z,a,own=render(g,future,dict(view=C.inverse()))
                pic=(to_np(rgb).clip(0,1)*255).round().astype('uint8')
                Image.fromarray(pic).save(d/f'{mode}-{t:05}.png')
                np.savez_compressed(d/f'{mode}-{t:05}.npz',depth=to_np(z),alpha=to_np(a),
                                    car=to_np(own[...,1]),ground=to_np(own[...,0]))
    return queries, K.tolist(), spec


def capture(clip,anchors,queries,K,spec,port):
    orig=Path('E:/reality-data/coverage-v2')/clip
    log=LOGS/clip
    idx=json.loads((log/'index.json').read_text())
    assert idx==json.loads((orig/'index.json').read_text())
    coverage=json.loads((orig/'_coverage.json').read_text())
    policy=coverage['catalog']['policy']
    assert policy['mode']=='controlled-pass'
    audit=[dict(idx=f['idx'],t=f['t'],ego=f['ego'],traffic=[dict(v,type=v['cls']) for v in f['vehicles']],
                pedestrians=None) for f in coverage['frames']]
    for f in anchors:
        d=DEST/f'{clip}-f{f}'
        frames=[]
        for t in (f-1,f,f+1,f+4):
            assert audit[t]['idx']==t and idx['frames'][t]['t']==audit[t]['t']
            for name in idx['frames'][t]['imgs']:
                assert (log/name).read_bytes()==(orig/name).read_bytes()
            frames.append(dict(frame=t,t=audit[t]['t'],audit=audit[t],previous_audit=audit[t-1],
                               c2world0=queries.get(t,queries[f+1])))
        plan=dict(evaluation_only=True,trace_source_labels=True,trace_instances=True,clip=clip,
                  source_dir=str(log),policy=policy,seed=idx['seed'],type=idx['type'],clipSec=idx['clipSec'],
                  hz=idx['hz'],initial_ego=audit[0]['ego'],first_t=audit[0]['t'],calib=idx['calib'],
                  ego_samples=[a['ego'] for a in audit[:f+5]],
                  width=640,height=360,anchor=f,holdout=f%6,K=K,camera=spec,frames=frames)
        path=d/'plan.json'
        path.write_text(json.dumps(plan))
        subprocess.run(['node',str(HERE/'render_reference.mjs'),f'--port={port}',f'--out={d}',f'--plan={path}'],check=True)


def score(clip,f,queries,K):
    d=DEST/f'{clip}-f{f}'
    plan=json.loads((d/'plan.json').read_text())
    assert plan['K']==K and plan['clip']==clip and plan['anchor']==f
    checks=json.loads((d/'render-checks.json').read_text())['checks']
    assert len(checks)==4 and max(max(x['pose_max_error'],x['intrinsic_max_error']) for x in checks)<1e-5
    roots={}
    errors=[]
    for frame in plan['frames']:
        t=frame['frame']
        roots[t]=json.loads((d/f'roots-{t:05}.json').read_text())
        if t>f:
            assert np.allclose(queries[t],frame['c2world0'],rtol=0,atol=1e-5)
        for k in range(6):
            orig=read(LOGS/clip/f'images/{t:05}_c{k}.jpg')
            replay=read(d/f'source-{t:05}-c{k}.jpg')
            errors.append(float(abs(orig.astype(float)-replay).mean()/255))
    print(clip,f,'source replay max L1',max(errors),flush=True)
    if max(errors)>.01:
        raise ValueError('Replay RGB mismatch')
    views=[source_view(d,plan,t,k,roots[t]) for t in (f-1,f) for k in range(6) if (t,k)!=(f,f%6)]
    rows=[]
    for t in (f+1,f+4):
        z,cls,idx=geometry(d/f'depth-{t:05}.png',d/f'visible-{t:05}.png',len(roots[t]['objects']))
        support=to_np(visibility(views,roots[t],gpu(queries[t]),gpu(K),z,cls,idx)<=1)
        cls=to_np(cls)
        z=to_np(z)
        truth=read(d/f'truth-{t:05}.png').astype(float)
        for mode in ('original','static','facades','static_boxes','panels','panels_boxes'):
            with np.load(d/f'{mode}-{t:05}.npz') as pred:
                rgb=read(d/f'{mode}-{t:05}.png')
                err=abs(rgb-truth).mean(2)/255
                close=(pred['alpha']>=.5)&(abs(pred['depth']-z)<.1+.02*z)
                row=dict(clip=clip,mode=mode,frame=t,anchor=f,source_max_l1=max(errors),full_l1=float(err.mean()))
                for key,code in [('car',2),('ground',1),('building',7)]:
                    m=cls==code
                    if not m.any():continue
                    row[key+'_pixels']=int(m.sum())
                    row[key+'_l1']=float(err[m].mean())
                    row[key+'_depth_ok']=float(close[m].mean())
                    row[key+'_from_ground']=float(pred['ground'][m].mean())
                    if (m&support).any():
                        row[key+'_depth_ok_supported']=float(close[m&support].mean())
                        row[key+'_supported']=float(support[m].mean())
                rows.append(row)
    return rows


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--reuse',action='store_true')
    ap.add_argument('--port',type=int,default=5189)
    args=ap.parse_args()
    model=load_frozen()
    validation=json.loads((RUN/'review-cases.json').read_text())['validation']
    for clip,anchors in CASES.items():
        available=[r['frame'] for r in validation if r['clip']==clip]
        assert anchors==(min(available),max(available))
        queries,K,spec=predict(model,clip,anchors)
        if not args.reuse:
            capture(clip,anchors,queries,K,spec,args.port)
        rows=[r for f in anchors for r in score(clip,f,queries,K)]
        report(rows,clip,DEST)
    refresh_viewer()
