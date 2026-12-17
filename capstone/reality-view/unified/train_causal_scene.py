"""Fresh causal RGB/ANNA scene, followed by detached conditional pixel MeanFlow.

Manifest supplies clip splits only; old episode tensors/poses are never loaded.
Future RGB/depth/classes are supervision only. No LiDAR optimization loss.
"""
import argparse
from collections import OrderedDict
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from anna import alignment_loss
from anna_model import Activations
from causal_data import CausalClip,prepare,observation,VERSION as DATA_VERSION
from causal_render import save_review
from causal_video import Painter,conditions,meanflow_loss,sample,VERSION as VIDEO_VERSION
from causal_video import geometry_view_condition,augment_warp_coverage,endpoint_loss,ENDPOINT_VERSION
from chase import camera
from data import atomic_save,fingerprint,sensor_signature
from fast_sampling import prepare_members,sample_members
from model import render,target_to_device
from rgb_causal_model import Reconstructor,VERSION
from rgb_data import device
from rgb_objective import image_loss
from train_anna import write_json
import bev_common


def photo_loss(g,data,target):
    # Positive measured actor pixels must retain foreground ownership. No missing
    # LiDAR pixel is a negative label and all RGB pixels still receive photo loss.
    return image_loss(g,data,target,actor_coverage=.05)


def scene_step(model,optimizer,loaded,step,total):
    model.train();optimizer.zero_grad(set_to_none=True)
    lr=1e-5+9e-5*.5*(1+math.cos(math.pi*step/total))
    for group in optimizer.param_groups:group['lr']=lr
    capture=Activations(model);layers=[[],[],[]];tasks=[];values=[]
    try:
        for j,(cpu,target,_) in enumerate(loaded):
            data=device(cpu);g,aux=model(data)
            selected=sample_members(prepare_members(dict(kind=cpu['kind'],group=cpu['query_group'])),step*2+j).cuda()
            for i,h in enumerate(capture.values):layers[i].append(h[selected])
            capture.values.clear()
            photo,v=photo_loss(g,data,target_to_device(target,'cuda'));tasks.append(photo);values.append(v)
        task=torch.stack(tasks).mean()
        reg=alignment_loss([torch.cat(h) for h in layers],torch.Generator(device='cuda').manual_seed(200000+step),ks=(128,25,5))
        strength=.3*min(1.,max(0.,(step-100)/400))
        loss=task+strength*reg
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite causal RGB+ANNA objective')
        loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
        return dict(task=float(task.detach()),anna=float(reg.detach()),anna_strength=strength,lr=lr,gradient_norm=float(norm),views=values)
    finally:capture.close()


def video_targets(stream,frame,cam):
    targets=[];kinds=[]
    for f in range(frame+1,frame+5):
        target=observation(stream,f,cam)
        targets.append(F.interpolate(target['rgb'].permute(2,0,1)[None].float()/255,(192,320),mode='bilinear',align_corners=False)[0])
        kinds.append(F.interpolate(target['kind'][None,None].float(),(192,320),mode='nearest')[0,0].long())
    return torch.stack(targets)[None].cuda(),torch.stack(kinds)[None].cuda()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--manifest',required=True);ap.add_argument('--out',required=True)
    ap.add_argument('--root',default='E:/reality-data/rgb-reviewed-20261207');ap.add_argument('--steps',type=int,default=50000)
    ap.add_argument('--eval-every',type=int,default=1000);ap.add_argument('--seed',type=int,default=91213)
    ap.add_argument('--resume',action='store_true');ap.add_argument('--stop-at',type=int)
    ap.add_argument('--parent');ap.add_argument('--endpoint-stage',action='store_true')
    ap.add_argument('--geometry-warmup',type=int,default=500)
    args=ap.parse_args();assert args.steps>=2000 and args.eval_every>0
    if bool(args.parent)!=args.endpoint_stage:ap.error('--parent and --endpoint-stage must be supplied together')
    torch.set_num_threads(4);torch.manual_seed(args.seed)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True);root=Path(args.root)
    manifest=json.loads(Path(args.manifest).read_text());splits={s:sorted({r['clip'] for r in manifest['episodes'] if r['split']==s}) for s in ('train','validation','test')}
    assert all(splits.values()) and not set(splits['train'])&(set(splits['validation'])|set(splits['test'])) and not set(splits['validation'])&set(splits['test'])
    streams={c:CausalClip(root/c) for s in splits.values() for c in s}
    here=Path(__file__).resolve().parent
    code={str(p.relative_to(here.parent)):fingerprint(p) for folder in (here,here.parent/'teacher',here.parent/'autolabel') for p in sorted(folder.glob('*.py'))}
    sensors={c:dict(index=fingerprint(root/c/'index.json'),labels=fingerprint(root/c/'autolabel.json'),sensor_signature=sensor_signature(stream.clip)) for c,stream in streams.items()}
    plan=dict(version=VERSION,data_version=DATA_VERSION,video_version=VIDEO_VERSION,seed=args.seed,steps=args.steps,eval_every=args.eval_every,
              scene_config=dict(width=256,channels=96),painter_config=dict(context_dim=302,width=64),manifest_sha=fingerprint(args.manifest),
              code=code,sensors=sensors,decoder_sha=fingerprint(bev_common.__file__),sensor_class_table_sha=fingerprint(bev_common.sensors_js_path()),
              initialization='random scene and painter; no old/pretrained weights',splits=splits,scene_lr=[1e-4,1e-5],video_lr=1e-4,
              anna=dict(strength=.3,warmup=[100,500],ks=[128,25,5],paired_distinct_clips=True),
              video_start=200,video_every=2,video_frames=4,video_size=[320,192],chase=camera()[2],
              input='two timestamps, eleven RGB images; held-out current camera excluded; prefix-only CAN/proposals; current scan context',
              geometry='RGB photo+edges+markings+positive sparse actor ownership; no LiDAR optimization loss; far GS plus separate appearance prior',
              temporal='current CAN/prefix actor velocity extrapolation; predicted GS depth warp; future RGB/class LOSS targets only; detached geometry',
              limits='CAN drift/proposal errors; no dense chase GT; native 5/10 Hz; four-frame forecast, not persistent autoregressive memory or 36 FPS')
    parent=None
    if args.endpoint_stage:
        parent=torch.load(args.parent,weights_only=False,map_location='cpu')
        assert parent['experiment']['scene_config']==plan['scene_config'] and parent['experiment']['painter_config']==plan['painter_config']
        assert parent['experiment']['sensors']==sensors and parent['experiment']['splits']==splits
        plan.update(parent=dict(path=str(Path(args.parent).resolve()),sha=fingerprint(args.parent),step=parent['step'],video_updates=parent['video_updates']),
                    initialization='inherit both models and scene Adam from exact random-origin parent; fresh painter Adam',
                    endpoint=dict(version=ENDPOINT_VERSION,geometry_warmup=args.geometry_warmup,
                        policy='exact one-NFE primary RGB/MSE/edge/temporal/actor loss; .1 meanflow regularizer; block warp coverage augmentation; geometry/ray view conditioning, no absolute pose FiLM',
                        video_optimizer='fresh Adam; scene Adam continued from parent'),video_start=1)
    if (out/'STOP').exists():raise ValueError('Remove STOP explicitly before resume')
    if (out/'experiment.json').exists():
        if not args.resume or json.loads((out/'experiment.json').read_text())!=plan:raise ValueError('Exact resume contract mismatch')
    else:
        if args.resume:raise ValueError('No experiment to resume')
        write_json(out/'experiment.json',plan)
    model=Reconstructor(**plan['scene_config']).cuda();painter=Painter(**plan['painter_config']).cuda()
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-4);video_optimizer=torch.optim.Adam(painter.parameters(),lr=1e-4)
    start=0;video_updates=0
    if args.resume:
        ck=torch.load(out/'latest.pt',map_location='cuda',weights_only=False);assert ck['experiment']==plan
        model.load_state_dict(ck['scene']);painter.load_state_dict(ck['painter']);optimizer.load_state_dict(ck['optimizer']);video_optimizer.load_state_dict(ck['video_optimizer'])
        start=ck['step'];video_updates=ck['video_updates'];torch.set_rng_state(ck['rng'].cpu());torch.cuda.set_rng_state(ck['cuda_rng'].cpu())
    else:
        assert not optimizer.state and not video_optimizer.state
        if parent is not None:
            model.load_state_dict(parent['scene'],strict=True);painter.load_state_dict(parent['painter'],strict=True)
            optimizer.load_state_dict(parent['optimizer'])
        initial_name='initial-inherited.pt' if args.endpoint_stage else 'initial-random.pt'
        atomic_save(dict(scene=model.state_dict(),painter=painter.state_dict(),experiment=plan),out/initial_name)
    parent_step=0 if parent is None else parent['step']
    del parent
    # Every usable train timestamp participates, rather than only old offline windows.
    categories={cls:{} for cls in (1,2,3,4)}
    for clip in splits['train']:
        stream=streams[clip]
        for frame in range(2,stream.clip.n-4):
            categories[1].setdefault(clip,[]).append(frame)
            names={d['cls'] for d in stream.detections[frame]}
            for cls,name in ((2,'vehicle'),(3,'motorcycle'),(4,'pedestrian')):
                if name in names:categories[cls].setdefault(clip,[]).append(frame)
    assert all(len(v)>=2 for v in categories.values())
    write_json(out/'sampling.json',dict(policy='class/clip balanced; vehicle doubled; two distinct clips per scene step',
        anchors=sum(map(len,categories[1].values())),class_anchors={c:sum(map(len,v.values())) for c,v in categories.items()}))
    cache=OrderedDict()
    def get(clip,frame,cam):
        key=(clip,frame,cam)
        if key not in cache:
            cpu,meta=prepare(streams[clip],frame,cam);target=observation(streams[clip],frame,cam)
            cache[key]=(cpu,target,meta)
            if len(cache)>32:cache.popitem(last=False)
        else:cache.move_to_end(key)
        return cache[key]
    validation=[r for r in manifest['episodes'] if r['split']=='validation']
    previews=[next(r for r in validation if r['clip']==c) for c in splits['validation']]
    for token in ('queue','roundabout'):
        matches=[r for r in manifest['episodes'] if r['split']=='train' and token in r['clip']]
        if matches:previews.append(matches[len(matches)//2])
    write_json(out/'review-cases.json',dict(validation=validation,previews=previews))
    log=(out/'training.jsonl').open('a',encoding='utf-8',buffering=1);begin=time.time();last_review=start
    def status(state,step,**extra):write_json(out/'status.json',dict(state=state,step=step,parent_step=parent_step,target=args.steps,video_updates=video_updates,pid=os.getpid(),last_review=last_review,seconds=time.time()-begin,**extra))
    def save(step):
        ck=dict(scene=model.state_dict(),painter=painter.state_dict(),optimizer=optimizer.state_dict(),video_optimizer=video_optimizer.state_dict(),step=step,
                video_updates=video_updates,experiment=plan,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state())
        atomic_save(ck,out/'latest.pt')
        if step and step%5000==0:atomic_save(ck,out/f'step-{step:06d}.pt')
    @torch.no_grad()
    def review(step,full=False):
        status('evaluating',step);model.eval();painter.eval();results=[]
        directory=out/'review'/f'step-{step:06d}';directory.mkdir(parents=True,exist_ok=True)
        rows=validation if full else [r for r in previews if r['split']=='validation']
        for row in rows:
            frame=row['frame'];cam=frame%6;cpu,target,meta=get(row['clip'],frame,cam);data=device(cpu);g,_=model(data)
            loss,v=photo_loss(g,data,target_to_device(target,'cuda'));results.append(dict(clip=row['clip'],frame=frame,camera=cam,photo=float(loss),metrics=v))
        for row in previews:
            frame=row['frame'];cam=frame%6;cpu,_,meta=get(row['clip'],frame,cam);data=device(cpu)
            folder=directory/f'{row["clip"]}-{frame:04d}'
            stats=save_review(folder,model,data);write_json(folder/'coverage.json',dict(**stats,input=meta))
        # Keep known-camera target comparisons separate from unsupported chase view.
        row=previews[0];frame=row['frame'];cam=frame%6
        if (video_updates or args.endpoint_stage) and frame+4<streams[row['clip']].clip.n:
            data=device(get(row['clip'],frame,cam)[0]);cond=conditions(model,data,cam)
            if args.endpoint_stage:cond=geometry_view_condition(cond)
            target,kind=video_targets(streams[row['clip']],frame,cam);prediction=sample(painter,cond,seed=1)
            frames=[]
            for i in range(4):
                panels=[target[0,i],cond['coarse'][0,i],prediction[0,i]]
                panel=torch.cat(panels,2).permute(1,2,0).cpu().numpy();frames.append(Image.fromarray((panel.clip(0,1)*255).round().astype(np.uint8)))
            frames[0].save(directory/'sensor-target-coarse-painter.gif',save_all=True,append_images=frames[1:],duration=round(data['dt']*1000),loop=0)
            c2e,K,_=camera();chase=conditions(model,data,cam,height=360,width=640,camera_override=(torch.tensor(c2e,device='cuda'),torch.tensor(K,device='cuda')))
            if args.endpoint_stage:chase=geometry_view_condition(chase)
            result=sample(painter,chase,seed=1)[0].permute(0,2,3,1).cpu().numpy()
            frames=[Image.fromarray((f*255).round().astype(np.uint8)) for f in result]
            frames[0].save(directory/'chase-four-frame.gif',save_all=True,append_images=frames[1:],duration=round(data['dt']*1000),loop=0)
            write_json(directory/'video.json',dict(real_camera_l1=float((prediction-target).abs().mean()),native_dt=data['dt'],video_updates=video_updates,
                warning='No dense chase RGB ground truth. Four-frame forecast; not a 5-10 second autoregressive acceptance test.'))
        write_json(directory/'validation.json',dict(full=full,windows=len(results),results=results));print('REVIEW',step,'full',full,flush=True)
    try:
        status('starting',start)
        if not start:review(0);save(0)
        for step in range(start+1,args.steps+1):
            rng=random.Random(args.seed+step);cls=rng.choice([1,2,2,3,4]);clips=rng.sample(sorted(categories[cls]),2)
            selected=[(clip,rng.choice(categories[cls][clip]),rng.randrange(6)) for clip in clips]
            loaded=[get(*row) for row in selected]
            if args.endpoint_stage and step<=args.geometry_warmup:
                entry=dict(scene_frozen=True)
            else:entry=scene_step(model,optimizer,loaded,parent_step+step,parent_step+args.steps)
            entry.update(step=step,selected=selected,class_sample=cls)
            if (args.endpoint_stage and step<=args.geometry_warmup) or (step>=plan['video_start'] and step%plan['video_every']==0):
                index=(step//2)%2
                model.eval();painter.train();cpu,_,_=loaded[index];clip,frame,cam=selected[index]
                cond=conditions(model,device(cpu),cam);target,kind=video_targets(streams[clip],frame,cam)
                video_optimizer.zero_grad(set_to_none=True)
                generator=torch.Generator(device='cuda').manual_seed(args.seed+step)
                if args.endpoint_stage:
                    cond=augment_warp_coverage(geometry_view_condition(cond),generator)
                    loss,values=endpoint_loss(painter,cond,target,generator,kind)
                else:loss,values=meanflow_loss(painter,cond,target,generator,kind)
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite pixel MeanFlow loss')
                loss.backward();norm=torch.nn.utils.clip_grad_norm_(painter.parameters(),1.,error_if_nonfinite=True);video_optimizer.step();video_updates+=1
                entry['video']=dict(**values,gradient_norm=float(norm),warp_fraction=float(cond['mask'].mean()))
                del loss,cond,target,kind
            entry.update(seconds=time.time()-begin,peak_gpu_gb=torch.cuda.max_memory_allocated()/1e9)
            log.write(json.dumps(entry)+'\n')
            if step==1 or step%25==0:print(json.dumps({k:v for k,v in entry.items() if k not in ('views',)}),flush=True)
            stopping=(out/'STOP').exists() or (args.stop_at is not None and step>=args.stop_at)
            if step in (100,200,500) or step%args.eval_every==0 or step==args.steps or stopping:
                review(step,full=step>=500);last_review=step;save(step)
            elif step%25==0:save(step)
            if step%5==0 or stopping:status('stopped' if stopping else 'running',step)
            if stopping:break
        status('complete' if step==args.steps else 'stopped',step)
    except BaseException as error:
        status('failed',locals().get('step',start),error=repr(error));raise
    finally:log.close()


if __name__=='__main__':main()
