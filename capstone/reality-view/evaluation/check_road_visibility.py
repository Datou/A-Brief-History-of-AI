"""Frozen checkpoint ablation. No simulator data enters either sensor branch."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from oracle_capture import BASE, CLIPS, OUT

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'unified'))
from causal_data import CausalClip, prepare, observation
from causal_video import future_transforms
from chase import camera
from ground_visibility import road_occlusion
from model import render, target_to_device
from rgb_causal_model import Reconstructor
from rgb_data import device
from rgb_objective import image_loss

RUN = Path('C:/Users/doggi/.codex/data/reality-causal-endpoint-v2-20261211')
LOGS = Path('E:/reality-data/rgb-reviewed-20261207')
MODES = ('original','boxes','boxes_lidar')


def variants(model, stream, f, k):
    data=device(prepare(stream,f,k)[0])
    assert not ((data['source_frames']==f)&(data['source_cameras']==k)).any()
    assert data['source_frames'].max()==f
    boxes=road_occlusion(data)
    both=road_occlusion(data,stream,f)
    assert (both|~boxes).all()
    scenes=[model(x)[0] for x in (data,dict(data,road_occluded=boxes),dict(data,road_occluded=both))]
    return data,dict(zip(MODES,scenes))


def to_np(t):
    return t.detach().cpu().numpy()


def chase(model,clip,build=variants,output_dir=OUT):
    d=OUT/clip
    (output_dir/clip).mkdir(exist_ok=True,parents=True)
    data,scenes=build(model,CausalClip(LOGS/clip),5,5)
    P,K,_=camera()
    rows=[]
    for f in range(6,10):
        ego,transforms=future_transforms(data,(f-5)*data['dt'])
        future=dict(data,K=torch.tensor(K,device='cuda'),width=640,height=360,transform=transforms)
        view=(ego@torch.tensor(P,device='cuda')).inverse()
        outputs={key:render(g,future,dict(view=view)) for key,g in scenes.items()}
        # Only scoring below uses the oracle files.
        stem=f'{f:05}'
        truth=np.asarray(Image.open(d/f'truth-{stem}.png'))[:,:,:3].astype(float)
        cls=np.asarray(Image.open(d/f'visible-{stem}.png'))[:,:,0]
        depth=np.asarray(Image.open(d/f'depth-{stem}.png')).astype(float)
        depth=depth[:,:,0]*2.56+depth[:,:,1]*.01
        support=np.load(d/f'past11-supported-{stem}.npy')
        cars=cls==2
        for mode,(rgb,z,a,owner) in outputs.items():
            pic=(to_np(rgb).clip(0,1)*255).round().astype('uint8')
            if mode=='original':
                ref=np.asarray(Image.open(BASE/(clip+'-f5')/f'latest-coarse-{stem}.png')).astype(float)
                assert abs(pic-ref).max()<=1 and abs(pic-ref).mean()<.001
            Image.fromarray(pic).save(output_dir/clip/f'{mode}-{stem}.png')
            error=abs(pic-truth).mean(-1)/255
            close=(to_np(a)>=.5)&(abs(to_np(z)-depth)<.1+.02*depth)
            car=to_np(owner[...,1])>=.5
            row=dict(clip=clip,frame=f,mode=mode,full_l1=float(error.mean()),
                     car_iou=float((car&cars).sum()/(car|cars).sum()))
            for key,mask in [('car',cars),('ground',cls==1),('building',cls==7),('non_sky',cls!=8)]:
                row[key+'_from_ground']=float(to_np(owner[...,0])[mask].mean())
                row[key+'_from_car']=float(to_np(owner[...,1])[mask].mean())
                row[key+'_from_background']=float(1-to_np(a)[mask].mean())
                row[key+'_from_static_far']=float(to_np(a-owner.sum(-1))[mask].mean())
                row[key+'_from_ground_supported']=float(to_np(owner[...,0])[mask&support].mean())
                row[key+'_l1']=float(error[mask].mean())
                row[key+'_depth_ok']=float(close[mask].mean())
                row[key+'_depth_ok_supported']=float(close[mask&support].mean())
                row[key+'_l1_supported']=float(error[mask&support].mean())
            rows.append(row)
    return rows


def validate(model,build=variants):
    rows=[]
    cases=json.loads((RUN/'review-cases.json').read_text())['validation']
    frozen=json.loads((RUN/'review/step-027187/validation.json').read_text())['results']
    streams={c:CausalClip(LOGS/c) for c in {r['clip'] for r in cases}}
    for n,case in enumerate(cases):
        name,f=case['clip'],case['frame']
        stream=streams[name]
        for k in range(6):
            data,scenes=build(model,stream,f,k)
            target=target_to_device(observation(stream,f,k),'cuda')
            for mode,g in scenes.items():
                _,v=image_loss(g,data,target,actor_coverage=.05)
                if k==f%6 and mode=='original':
                    assert (name,f,k)==tuple(frozen[n][x] for x in ['clip','frame','camera'])
                    assert abs(v['full_rgb_l1']-frozen[n]['metrics']['full_rgb_l1'])<.0001
                rows.append(dict(clip=name,frame=f,camera=k,mode=mode,**v))
        if n%5==0:print(n+1,len(cases),flush=True)
    return rows


def report(rows,name,output_dir=OUT):
    summary={}
    for mode in dict.fromkeys(r['mode'] for r in rows):
        group=[r for r in rows if r['mode']==mode]
        keys=set().union(*(r.keys() for r in group))-{'mode','frame','camera','clip'}
        summary[mode]={k:float(np.mean([r[k] for r in group if k in r])) for k in sorted(keys)}
    print(name,{k:{m:round(x,5) for m,x in v.items() if m in ('building_depth_ok_supported','building_l1','ground_l1','car_l1','full_l1','full_rgb_l1','vehicle_l1')} for k,v in summary.items()},flush=True)
    (output_dir/(name+'.json')).write_text(json.dumps(dict(summary=summary,rows=rows),indent=2,allow_nan=False))


def load_frozen():
    torch.set_grad_enabled(False)
    torch.set_num_threads(4)
    assert hashlib.sha256((RUN/'latest.pt').read_bytes()).hexdigest()=='0ea2cfa9391a7cbe549530a46da1264a59d0b8a3ae27d7817ff426f5c82f6ea8'
    ck=torch.load(RUN/'latest.pt',map_location='cuda',weights_only=False)
    model=Reconstructor(**ck['experiment']['scene_config']).cuda().eval()
    model.load_state_dict(ck['scene'])
    return model


if __name__=='__main__':
    model=load_frozen()
    for clip in CLIPS:
        report(chase(model,clip),clip+'-ablation')
    if '--chase-only' not in sys.argv:
        report(validate(model),'heldout')
