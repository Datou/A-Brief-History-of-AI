"""Fresh paired RGB+ANNA training; LiDAR only in a separate guarded position arm."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import time

import torch
from PIL import Image
from anna import alignment_loss
from anna_model import Activations
from chase import camera,target as chase_target,predict,metrics,save_images
from data import REVISION,atomic_save,fingerprint
from fast_sampling import prepare_members,sample_members
from model import target_to_device
from motion import code_hash
from rgb_data import prepare,device
from rgb_primary_model import Reconstructor,VERSION
from rgb_primary_lidar import guarded_step
from rgb_objective import image_loss
from train import read_episode,verify_sensors
from train_anna import write_json
import bev_common


def update(arm,loaded,cls,step,plan):
    model,opt=arm['model'],arm['optimizer'];model.train();opt.zero_grad(set_to_none=True)
    lr=plan['final_lr']+(plan['lr']-plan['final_lr'])*.5*(1+math.cos(math.pi*step/plan['steps']))
    for group in opt.param_groups:group['lr']=lr
    capture=Activations(model);layers=[[],[],[]];tasks=[];values=[];examples=[]
    try:
        for j,(raw,cpu,members,_) in enumerate(loaded):
            data=device(cpu);g,aux=model(data);selected=sample_members(members,step*2+j).cuda()
            for i,h in enumerate(capture.values):layers[i].append(h[selected])
            capture.values.clear()
            candidates=[k for k,t in enumerate(raw['targets']) if int((t['kind']==cls).sum())>=8]
            if not candidates:raise ValueError('Sampled class has no target RGB support')
            cam=random.Random(step*2+j).choice(candidates)
            observed=target_to_device(raw['targets'][cam],'cuda')
            photo,v=image_loss(g,data,observed)
            displacement=g['means'][-len(data['anchors']):]-data['anchors']
            tasks.append(photo+.001*displacement.square().mean());values.append(v)
            destination,_=chase_target(raw);examples.append((data,observed,destination))
        task=torch.stack(tasks).mean()
        reg=alignment_loss([torch.cat(h) for h in layers],torch.Generator(device='cuda').manual_seed(200000+step),ks=(128,25,5))
        lam=.3*min(1.,max(0.,(step-1000)/1000));loss=task+lam*reg
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite RGB+ANNA objective')
        loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
        entry=dict(step=step,arm=arm['name'],task=float(task.detach()),anna=float(reg.detach()),lam=lam,
                   gradient_norm=float(norm),lr=lr,views=values)
        del layers,tasks,loss,task,reg,g,aux,photo,displacement
    finally:capture.close()
    # Hooks have been removed and RGB Adam has completed. Geometry cannot affect
    # its state, source CNN, colour, opacity, scale, rotations or extent parameters.
    if arm['lidar'] and step>=plan['lidar_start'] and step%plan['lidar_every']==0:
        entry['lidar']=guarded_step(model,examples)
    return entry


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--manifest',required=True);ap.add_argument('--out',required=True)
    ap.add_argument('--steps',type=int,default=50000);ap.add_argument('--eval-every',type=int,default=1000)
    ap.add_argument('--seed',type=int,default=91212);ap.add_argument('--resume',action='store_true');ap.add_argument('--stop-at',type=int)
    args=ap.parse_args()
    if args.steps<2000 or args.eval_every<1:ap.error('Need >=2000 steps and positive review interval')
    torch.set_num_threads(4);torch.manual_seed(args.seed)
    manifest=json.loads(Path(args.manifest).read_text())
    if manifest['revision']!=REVISION or manifest['motion_code_hash']!=code_hash():raise ValueError('Stale sensor cache')
    split={s:[r for r in manifest['episodes'] if r['split']==s] for s in ('train','validation','test')}
    clips={s:{r['clip'] for r in rows} for s,rows in split.items()}
    assert all(split.values()) and not clips['train']&(clips['validation']|clips['test']) and not clips['validation']&clips['test']
    here=Path(__file__).parent;out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    plan=dict(version=VERSION,config=dict(width=256,channels=96,actor_resolution=20),image_size=[480,288],
              steps=args.steps,eval_every=args.eval_every,seed=args.seed,initialization='random; no old/pretrained tensors',
              manifest_sha=fingerprint(args.manifest),episodes={r['path']:fingerprint(r['path']) for r in manifest['episodes']},
              code={str(p.relative_to(here.parent)):fingerprint(p) for folder in (here,here.parent/'teacher',here.parent/'autolabel') for p in sorted(folder.glob('*.py'))},
              sensor_decoder_sha=fingerprint(bev_common.__file__),sensor_class_table_sha=fingerprint(bev_common.sensors_js_path()),
              lr=1e-4,final_lr=1e-5,anna_strength=.3,anna_warmup=[1000,2000],camera=camera()[2],
              lidar_start=1000,lidar_every=10,
              inputs='Full RGB + calibration + sensor-derived coarse tracks/ground. Fixed background deferred. No LiDAR depth feature gating.',
              lidar='Experimental arm only: reliable, non-grazing, nearby 3sigma point-to-plane tolerance; position head only, <=2cm per accepted proposal. No free-space/opacity/scale objective.',
              guards='On both sampled training windows: dense RGB/edge/marking/class L1 and coverage, plus <=.003/.005 chase RGB drift and <=.01 ownership drop. Local safeguards, not dense novel-view truth.',
              acceptance='Raw default-chase first; independent RGB+ANNA control never receives geometry steps. No automatic best/deployment promotion.')
    if (out/'STOP').exists():raise ValueError('Explicit STOP removal required before resume')
    if (out/'experiment.json').exists():
        if not args.resume or json.loads((out/'experiment.json').read_text())!=plan:raise ValueError('Exact resume contract mismatch')
    elif args.resume:raise ValueError('No experiment to resume')
    else:write_json(out/'experiment.json',plan);write_json(out/'data_manifest.json',split)
    initial=Reconstructor(**plan['config']).state_dict();arms=[]
    for name,lidar in [('rgb-anna',False),('rgb-anna-lidar-position',True)]:
        model=Reconstructor(**plan['config']).cuda();model.load_state_dict(initial,strict=True)
        opt=torch.optim.Adam(model.parameters(),lr=plan['lr']);directory=out/name;directory.mkdir(exist_ok=True)
        arm=dict(name=name,lidar=lidar,model=model,optimizer=opt,step=0)
        if args.resume:
            ck=torch.load(directory/'latest.pt',weights_only=False,map_location='cuda')
            if ck['experiment']!=plan:raise ValueError('Checkpoint contract mismatch')
            model.load_state_dict(ck['model'],strict=True);opt.load_state_dict(ck['optimizer']);arm['step']=ck['step']
        else:assert not opt.state
        arms.append(arm)
    if len({a['step'] for a in arms})!=1:raise ValueError('Partial paired save; mismatched steps')
    if not args.resume:atomic_save(dict(model=initial,config=plan['config']),out/'initial-random.pt')
    categories={c:{} for c in (1,2,3,4)}
    for index,r in enumerate(split['train']):
        for c in r['kinds']:
            if c in categories:categories[c].setdefault(r['clip'],[]).append(index)
    assert all(len(c)>=2 for c in categories.values())
    rng=random.Random(args.seed);schedule=[]
    for _ in range(args.steps):
        c=rng.choice([1,2,2,3,4]);pair=rng.sample(sorted(categories[c]),2)
        schedule.append([c,[rng.choice(categories[c][clip]) for clip in pair]])
    write_json(out/'schedule.json',schedule);cache={};verified={}
    def get(row):
        if row['path'] not in cache:
            if fingerprint(row['path'])!=plan['episodes'][row['path']]:raise ValueError('Source episode changed')
            raw=read_episode(row,verified_sensors=verified)
            data,metadata=prepare(raw,image_size=plan['image_size'],actor_resolution=plan['config']['actor_resolution'])
            members=prepare_members(dict(kind=data['kind'],group=data['query_group']))
            cache[row['path']]=(raw,data,members,metadata)
            print('PREPARED',row['clip'],row['frame'],metadata['road_queries'],metadata['actor_queries'],flush=True)
        return cache[row['path']]
    review=[]
    for clip in sorted(clips['validation']):
        for cls in (1,2,3,4):
            rows=[r for r in split['validation'] if r['clip']==clip and cls in r['kinds']]
            if rows and rows[len(rows)//2] not in review:review.append(rows[len(rows)//2])
    for r in split['validation']:
        if 4 in r['kinds'] and r not in review:review.append(r)
    diagnostics=[]
    for token in ('queue','roundabout'):
        rows=[r for r in split['train'] if token in r['clip']]
        if rows:diagnostics.append(rows[len(rows)//2])
    write_json(out/'review-cases.json',dict(validation=review,training_diagnostics=diagnostics))
    begin=time.time();log=(out/'training.jsonl').open('a',encoding='utf-8',buffering=1)
    @torch.no_grad()
    def review_and_save(step):
        write_json(out/'status.json',dict(state='evaluating',step=step,target=args.steps,pid=os.getpid()))
        all_results={}
        for arm in arms:
            model=arm['model'];model.eval();results=[]
            for row in split['validation']+diagnostics:
                raw,cpu,_,_=get(row);data=device(cpu);g,_=model(data)
                destination,_=chase_target(raw);prediction=predict(g,data,destination)
                rgb_values=[]
                cameras=sorted({0,max(range(6),key=lambda k:int((raw['targets'][k]['kind']>=2).sum()))})
                for cam in cameras:
                    photo,values=image_loss(g,data,target_to_device(raw['targets'][cam],'cuda'))
                    rgb_values.append(dict(camera=cam,objective=float(photo),**values))
                results.append(dict(clip=row['clip'],frame=row['frame'],split=row['split'],metrics=metrics(prediction,destination),sensor_rgb=rgb_values))
                if row in review or row in diagnostics:
                    folder=out/'review'/f'step-{step:06d}'/arm['name']/f'{row["clip"]}-{row["frame"]:04d}'
                    save_images(folder,prediction,destination)
                    # Diagnostic only: never paint missing geometry into the RGB.
                    missing=(prediction[2]<.01).byte().cpu().numpy()*255
                    Image.fromarray(missing).save(folder/'uncovered.png')
                del data,g,prediction
            all_results[arm['name']]=results
            ck=dict(version=VERSION,config=plan['config'],model=model.state_dict(),optimizer=arm['optimizer'].state_dict(),
                    step=step,experiment=plan,initialization='random')
            atomic_save(ck,out/arm['name']/'latest.pt');atomic_save(ck,out/arm['name']/f'step-{step:06d}.pt')
        write_json(out/'review'/f'step-{step:06d}'/'diagnostics.json',all_results)
        verify_sensors(verified);print('RGB/CHASE REVIEW SAVED',step,flush=True)
    start=arms[0]['step'];last_review=start
    if not start:review_and_save(0)
    for step in range(start+1,args.steps+1):
        cls,indices=schedule[step-1];loaded=[get(split['train'][i]) for i in indices]
        for arm in arms:
            entry=update(arm,loaded,cls,step,plan);entry['seconds']=time.time()-begin
            if step==1 or step%10==0:log.write(json.dumps(entry)+'\n')
            if step==1 or step%25==0:print(json.dumps({k:v for k,v in entry.items() if k not in ('views','lidar')}),flush=True)
        stopping=(out/'STOP').exists() or (args.stop_at is not None and step>=args.stop_at)
        if step in (100,500) or step%args.eval_every==0 or step==args.steps or stopping:
            review_and_save(step);last_review=step
        if step%10==0 or stopping or step==args.steps:
            write_json(out/'status.json',dict(state='stopped' if stopping else 'running',step=step,target=args.steps,pid=os.getpid(),last_review=last_review,seconds=time.time()-begin))
        if stopping:break
    verify_sensors(verified);log.close()
    write_json(out/'status.json',dict(state='complete' if step==args.steps else 'stopped',step=step,target=args.steps,last_review=last_review))


if __name__=='__main__':main()
