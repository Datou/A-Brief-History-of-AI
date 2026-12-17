"""Fresh paired RGB-led surface generation with geometry-only LiDAR supervision."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import time

import torch
from anna import alignment_loss
from anna_model import Activations
from chase import camera,target as chase_target,predict,metrics,save_images
from data import REVISION,atomic_save,fingerprint
from fast_sampling import prepare_members,sample_members
from model import target_to_device
from motion import code_hash
from rgb_data import prepare,device
from rgb_model import Reconstructor,VERSION
from rgb_objective import image_loss,geometry_loss
from train import read_episode,verify_sensors
from train_anna import write_json
import bev_common


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--manifest',required=True);ap.add_argument('--out',required=True)
    ap.add_argument('--steps',type=int,default=50000);ap.add_argument('--eval-every',type=int,default=1000)
    ap.add_argument('--seed',type=int,default=91211);ap.add_argument('--resume',action='store_true')
    ap.add_argument('--stop-at',type=int)
    args=ap.parse_args()
    if args.steps<2000 or args.eval_every<1:ap.error('Need >=2000 steps and positive review interval')
    torch.set_num_threads(2);torch.manual_seed(args.seed)
    manifest=json.loads(Path(args.manifest).read_text())
    if manifest['revision']!=REVISION or manifest['motion_code_hash']!=code_hash():raise ValueError('Stale sensor cache')
    split={s:[r for r in manifest['episodes'] if r['split']==s] for s in ('train','validation','test')}
    clips={s:{r['clip'] for r in rows} for s,rows in split.items()}
    assert all(split.values()) and not clips['train']&(clips['validation']|clips['test']) and not clips['validation']&clips['test']
    here=Path(__file__).parent
    plan=dict(version=VERSION,config=dict(width=128,channels=64),steps=args.steps,eval_every=args.eval_every,seed=args.seed,
              initialization='random CNN, shared decoder and query embeddings; no pretrained/old network tensors',
              manifest_sha=fingerprint(args.manifest),episodes={r['path']:fingerprint(r['path']) for r in manifest['episodes']},
              code={str(p.relative_to(here.parent)):fingerprint(p) for folder in (here,here.parent/'teacher',here.parent/'autolabel') for p in sorted(folder.glob('*.py'))},
              sensor_decoder_sha=fingerprint(bev_common.__file__),sensor_class_table_sha=fingerprint(bev_common.sensors_js_path()),
              strengths=[0.,.3],warmup=1000,full_at=2000,lr=1e-4,final_lr=1e-5,camera=camera()[2],
              inputs='Full RGB images + known cameras; sensor-derived coarse poses/dims and uncertain ground initialization. Fixed building context deferred.',
              geometry='Actual metric ray endpoint occupancy and before-hit free samples, uncertainty/class balanced. Proxy, not exact LiDAR renderer.',
              acceptance='Default-chase raw RGB/alpha plus held-out sensor checks; no dense novel RGB GT, no automatic best promotion')
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    if (out/'STOP').exists():raise ValueError('Explicit STOP removal required before resume')
    if (out/'experiment.json').exists():
        if not args.resume or json.loads((out/'experiment.json').read_text())!=plan:raise ValueError('Exact resume contract mismatch')
    elif args.resume:raise ValueError('No experiment to resume')
    else:
        write_json(out/'experiment.json',plan);write_json(out/'data_manifest.json',split)
    initial=Reconstructor(**plan['config']).state_dict();arms=[]
    for name,strength in [('none',0.),('anna-0.3',.3)]:
        model=Reconstructor(**plan['config']).cuda();model.load_state_dict(initial,strict=True)
        optimizer=torch.optim.Adam(model.parameters(),lr=plan['lr']);directory=out/name;directory.mkdir(exist_ok=True)
        arm=dict(name=name,strength=strength,model=model,optimizer=optimizer,step=0)
        if args.resume:
            ck=torch.load(directory/'latest.pt',weights_only=False,map_location='cuda')
            if ck['experiment']!=plan:raise ValueError('Checkpoint contract mismatch')
            model.load_state_dict(ck['model'],strict=True);optimizer.load_state_dict(ck['optimizer']);arm['step']=ck['step']
        arms.append(arm)
    if len({a['step'] for a in arms})!=1:raise ValueError('Partial paired save; mismatched steps')
    if not args.resume:atomic_save(dict(model=initial,config=plan['config']),out/'initial-random.pt')
    categories={c:{} for c in (1,2,3,4)}
    for r in split['train']:
        for c in r['kinds']:
            if c in categories:categories[c].setdefault(r['clip'],[]).append(r)
    assert all(len(c)>=2 for c in categories.values())
    rng=random.Random(args.seed);schedule=[]
    for _ in range(args.steps):
        c=rng.choice([1,2,2,3,4]);pair=rng.sample(sorted(categories[c]),2)
        schedule.append([c,[rng.choice(categories[c][clip]) for clip in pair]])
    write_json(out/'schedule.json',schedule)
    cache={};verified={}
    def get(row):
        if row['path'] not in cache:
            if fingerprint(row['path'])!=plan['episodes'][row['path']]:raise ValueError('Source episode changed')
            raw=read_episode(row,verified_sensors=verified)
            data,metadata=prepare(raw)
            members=prepare_members(dict(kind=data['kind'],group=data['query_group']))
            cache[row['path']]=(raw,data,members,metadata)
            print('PREPARED',row['clip'],row['frame'],metadata['road_queries'],metadata['actor_queries'],flush=True)
        return cache[row['path']]
    review=[]
    for clip in sorted(clips['validation']):
        rows=[r for r in split['validation'] if r['clip']==clip]
        for cls in (1,2,3,4):
            candidates=[r for r in rows if cls in r['kinds']]
            if candidates:
                row=candidates[len(candidates)//2]
                if row not in review:review.append(row)
    # Include every actually supported default-chase pedestrian validation window;
    # source-view class presence alone does not guarantee target-view visibility.
    for r in split['validation']:
        if 4 in r['kinds'] and r not in review:review.append(r)
    diagnostics=[]
    for token in ('queue','roundabout'):
        rows=[r for r in split['train'] if token in r['clip']]
        if rows:diagnostics.append(rows[len(rows)//2])
    write_json(out/'review-cases.json',dict(validation=review,training_diagnostics=diagnostics))
    begin=time.time();log=open(out/'training.jsonl','a',encoding='utf-8',buffering=1)
    @torch.no_grad()
    def review_and_save(step):
        write_json(out/'status.json',dict(state='evaluating',step=step,target=args.steps,pid=os.getpid()))
        all_results={}
        for arm in arms:
            model=arm['model'];model.eval();results=[]
            for row in split['validation']+diagnostics:
                raw,cpu,_,_=get(row);data=device(cpu);g,_=model(data)
                destination,_=chase_target(raw);prediction=predict(g,data,destination)
                results.append(dict(clip=row['clip'],frame=row['frame'],split=row['split'],metrics=metrics(prediction,destination)))
                if row in review or row in diagnostics:
                    folder=out/'review'/f'step-{step:06d}'/arm['name']/f'{row["clip"]}-{row["frame"]:04d}'
                    save_images(folder,prediction,destination)
                del data,g,prediction
            all_results[arm['name']]=results
            ck=dict(version=VERSION,config=plan['config'],model=model.state_dict(),optimizer=arm['optimizer'].state_dict(),
                    step=step,experiment=plan,anna_strength=arm['strength'],initialization='random')
            atomic_save(ck,out/arm['name']/'latest.pt');atomic_save(ck,out/arm['name']/f'step-{step:06d}.pt')
        write_json(out/'review'/f'step-{step:06d}'/'sparse-diagnostics.json',all_results)
        verify_sensors(verified);print('CHASE REVIEW SAVED',step,flush=True)
    start=arms[0]['step'];last_review=start
    if not start:review_and_save(0)
    write_json(out/'status.json',dict(state='running',step=start,target=args.steps,pid=os.getpid(),last_review=last_review))
    for step in range(start+1,args.steps+1):
        cls,rows=schedule[step-1];loaded=[get(r) for r in rows]
        for arm in arms:
            model,opt=arm['model'],arm['optimizer'];model.train();opt.zero_grad(set_to_none=True)
            lr=plan['final_lr']+(plan['lr']-plan['final_lr'])*.5*(1+math.cos(math.pi*step/args.steps))
            for group in opt.param_groups:group['lr']=lr
            capture=Activations(model);layers=[[],[],[]];tasks=[];values=[]
            try:
                for j,(raw,cpu,members,_) in enumerate(loaded):
                    data=device(cpu);g,aux=model(data);selected=sample_members(members,step*2+j).cuda()
                    for i,h in enumerate(capture.values):layers[i].append(h[selected])
                    capture.values.clear()
                    candidates=[k for k,t in enumerate(raw['targets']) if int((t['kind']==cls).sum())>=8]
                    if not candidates:raise ValueError('Sampled class has no RGB target support')
                    cam=random.Random(step*2+j).choice(candidates)
                    observed=target_to_device(raw['targets'][cam],'cuda')
                    photo,v=image_loss(g,data,observed);geo,gv=geometry_loss(g,data)
                    # A mild deformation prior cannot force unseen samples transparent.
                    displacement=(g['means'][-len(data['anchors']):]-data['anchors'])
                    task=photo+geo+.001*displacement.square().mean()
                    tasks.append(task);values.append(dict(v,**gv))
                task=torch.stack(tasks).mean()
                reg=alignment_loss([torch.cat(h) for h in layers],torch.Generator(device='cuda').manual_seed(100000+step),ks=(128,25,5))
                lam=arm['strength']*min(1.,max(0.,(step-1000)/1000))
                loss=task+lam*reg
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite objective')
                loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
                if step==1 or step%25==0:
                    entry=dict(step=step,arm=arm['name'],task=float(task.detach()),anna=float(reg.detach()),lam=lam,
                               gradient_norm=float(norm),lr=lr,seconds=time.time()-begin,views=values)
                    log.write(json.dumps(entry)+'\n');print(json.dumps(entry),flush=True)
            finally:capture.close()
            del data,g,aux,photo,geo,tasks,layers,loss,task,reg,observed,displacement
        stopping=(out/'STOP').exists() or (args.stop_at is not None and step>=args.stop_at)
        if step in (100,500) or step%args.eval_every==0 or step==args.steps or stopping:
            review_and_save(step);last_review=step
        if step%25==0 or stopping or step==args.steps:
            write_json(out/'status.json',dict(state='stopped' if stopping else 'running',step=step,target=args.steps,pid=os.getpid(),last_review=last_review,seconds=time.time()-begin))
        if stopping:break
    verify_sensors(verified);log.close()
    write_json(out/'status.json',dict(state='complete' if step==args.steps else 'stopped',step=step,target=args.steps,last_review=last_review))


if __name__=='__main__':main()
