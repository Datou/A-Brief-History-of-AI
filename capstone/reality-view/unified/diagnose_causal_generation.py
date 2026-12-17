"""Fixed-checkpoint endpoint/solver/resolution checks; no training or future input."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);ap.add_argument('--out',required=True)
    ap.add_argument('--all-cameras',action='store_true')
    args=ap.parse_args();run=Path(args.run);out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(run/'implementation/capstone/reality-view/unified'))
    from causal_data import CausalClip,prepare,observation
    from rgb_causal_model import Reconstructor
    from causal_video import Painter,conditions,warm_start
    from rgb_data import device
    from chase import camera
    torch.set_num_threads(4)
    ck=torch.load(run/'latest.pt',weights_only=False,map_location='cuda')
    scene=Reconstructor(**ck['experiment']['scene_config']).cuda().eval();scene.load_state_dict(ck['scene'])
    painter=Painter(**ck['experiment']['painter_config']).cuda().eval();painter.load_state_dict(ck['painter'])
    cases=json.loads((run/'review-cases.json').read_text())
    rows=cases['validation'] if args.all_cameras else [r for r in cases['previews'] if r['split']=='validation']
    if ck['experiment'].get('endpoint'):
        from causal_video import geometry_view_condition
        normalize=geometry_view_condition
    else:normalize=lambda condition:condition
    results=[]
    @torch.no_grad()
    def solve(condition,nfe=1,seed=1,noise=True):
        z=warm_start(condition,torch.Generator(device='cuda').manual_seed(seed)) if noise else condition['mask']*condition['warp']+(1-condition['mask'])*condition['coarse']
        for i in range(nfe):
            t=z.new_full((len(z),),1-i/nfe);r=z.new_full((len(z),),1-(i+1)/nfe)
            z=z-(t-r)[:,None,None,None,None]*painter(z,r,t,condition)
        return z.clamp(0,1)
    def metrics(pred,target,kind):
        error=(pred-target).abs().mean(2);values=dict(full=float(error.mean()))
        for cls,name in ((1,'ground'),(2,'vehicle'),(3,'motorcycle'),(4,'pedestrian')):
            if (kind==cls).any():values[name]=float(error[kind==cls].mean())
        values['edge']=float(((pred[...,1:]-pred[...,:-1])-(target[...,1:]-target[...,:-1])).abs().mean())
        return values
    def save(path,video):
        frames=[Image.fromarray((x.permute(1,2,0).cpu().numpy().clip(0,1)*255).round().astype(np.uint8)) for x in video[0]]
        frames[0].save(path,save_all=True,append_images=frames[1:],duration=100,loop=0)
    for row in rows:
        clip,frame=row['clip'],row['frame'];stream=CausalClip(Path('E:/reality-data/rgb-reviewed-20261207')/clip)
        for cam in (range(6) if args.all_cameras else sorted({0,2,frame%6})):
            cpu,_=prepare(stream,frame,cam);data=device(cpu)
            condition=normalize(conditions(scene,data,cam));targets=[];kinds=[]
            for f in range(frame+1,frame+5):
                obs=observation(stream,f,cam)
                targets.append(F.interpolate(obs['rgb'].permute(2,0,1)[None].float()/255,(192,320),mode='bilinear',align_corners=False)[0])
                kinds.append(F.interpolate(obs['kind'][None,None].float(),(192,320),mode='nearest')[0,0].long())
            target=torch.stack(targets)[None].cuda();kind=torch.stack(kinds)[None].cuda()
            entry=dict(clip=clip,frame=frame,camera=cam,coarse=metrics(condition['coarse'],target,kind),variants={})
            with torch.no_grad():
                for nfe in ((1,) if args.all_cameras else (1,2,4,8)):
                    pred=solve(condition,nfe);entry['variants'][f'nfe{nfe}']=metrics(pred,target,kind)
                if args.all_cameras:
                    results.append(entry);continue
                pred=solve(condition,noise=False);entry['variants']['zero_noise']=metrics(pred,target,kind)
                # This intentionally uses the target to diagnose training-time
                # interpolation only. It is NEVER an inference/conditioning path.
                start=warm_start(condition,torch.Generator(device='cuda').manual_seed(1))
                entry['interpolation_diagnostic']={}
                for t in (.2,.5,.9,1.):
                    z=(1-t)*target+t*start
                    estimate=z-t*painter(z,z.new_zeros(1),z.new_full((1,),t),condition)
                    entry['interpolation_diagnostic'][str(t)]=metrics(estimate.clamp(0,1),target,kind)
                if cam==0:
                    save(out/f'{clip}-sensor-target-coarse-one-eight.gif',torch.cat([target,condition['coarse'],solve(condition),solve(condition,8)],-1))
            results.append(entry)
        if args.all_cameras:
            print('DONE',clip,frame,flush=True);continue
        data=device(prepare(stream,frame,frame%6)[0]);c2e,K,_=camera();override=(torch.tensor(c2e,device='cuda'),torch.tensor(K,device='cuda'))
        with torch.no_grad():
            for height,width in ((192,320),(360,640)):
                cond=normalize(conditions(scene,data,frame%6,height=height,width=width,camera_override=override))
                one,eight,clean=solve(cond),solve(cond,8),solve(cond,noise=False)
                save(out/f'{clip}-chase-{width}x{height}-coarse-one-eight-clean.gif',torch.cat([cond['coarse'],one,eight,clean],-1))
                results.append(dict(clip=clip,chase=True,size=[width,height],mask_fraction=float(cond['mask'].mean()),
                    one_seed_difference=float((one-solve(cond,seed=2)).abs().mean()),
                    eight_seed_difference=float((eight-solve(cond,8,seed=2)).abs().mean())))
        print('DONE',clip,flush=True)
    (out/'diagnostics.json').write_text(json.dumps(dict(step=ck['step'],results=results),indent=2))
    print('CHECKPOINT',ck['step'],flush=True)


if __name__=='__main__':main()
