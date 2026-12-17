"""Adversarial prefix tests, real RGB/ANNA gradients, and far/sky layer checks."""
import argparse
import copy
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from causal_data import CausalClip,prepare,observation
from causal_render import save_review,chase_view
from rgb_data import device
from rgb_causal_model import Reconstructor
from model import render,target_to_device
from rgb_objective import image_loss
from anna import alignment_loss
from anna_model import Activations
from fast_sampling import sample_members,prepare_members

OUT=Path('D:/brilliant/out/check/causal-reality-20261211')
MANIFEST=Path('C:/Users/doggi/.codex/data/reality-rgb-reviewed-cache-20261207/manifest.json')


def equal_inputs(a,b):
    assert a.keys()==b.keys()
    for key in a:
        if torch.is_tensor(a[key]):torch.testing.assert_close(a[key],b[key],atol=0,rtol=0,msg=key)
        else:assert a[key]==b[key],key


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--shard',type=int);args=ap.parse_args()
    torch.set_num_threads(4);torch.manual_seed(91213);OUT.mkdir(exist_ok=True,parents=True)
    manifest=json.loads(MANIFEST.read_text());root=Path('E:/reality-data/rgb-reviewed-20261207')
    if args.shard is not None:
        count=0;streams={}
        for row in manifest['episodes'][args.shard::4]:
            stream=streams.setdefault(row['clip'],CausalClip(root/row['clip'])) if row['clip'] not in streams else streams[row['clip']]
            data,meta=prepare(stream,row['frame'],row['frame']%6)
            assert max(f for f,c in meta['source_inputs'])<=row['frame']
            assert [row['frame'],row['frame']%6] not in meta['source_inputs']
            assert meta['far_road_queries']>0 and torch.isfinite(data['anchors']).all()
            assert len(data['anchors'])==meta['road_queries']+meta['actor_count']*2400
            count+=1
        (OUT/f'data-check-{args.shard}.json').write_text(json.dumps(dict(passed=True,windows=count,shard=args.shard)))
        print('DATA CHECK',args.shard,count,flush=True);return
    stream=CausalClip(root/'tr-10206-town');frame=44
    cpu,meta=prepare(stream,frame,0)
    poisoned=copy.deepcopy(stream.index)
    for record in poisoned['frames'][frame+1:]:record.update(t=-1,can=dict(speed=float('nan'),yawRate=float('nan')),imgs=['FORBIDDEN']*6)
    labels=json.loads((root/'tr-10206-town/autolabel.json').read_text());labels['poses']='FORBIDDEN';labels['tracks']='FORBIDDEN'
    for i in range(frame+1,len(labels['detections'])):labels['detections'][i]=[dict(cls='FORBIDDEN')]
    reader=Path.read_text
    def poisoned_read(path,*args,**kwargs):
        return json.dumps(labels) if path.name=='autolabel.json' else reader(path,*args,**kwargs)
    with patch.object(Path,'read_text',poisoned_read):other=CausalClip(root/'tr-10206-town',index=poisoned)
    original_points=other.clip.points
    def guarded_points(i):
        assert i<=frame,'Future point access'
        return original_points(i)
    other.clip.points=guarded_points
    changed,_=prepare(other,frame,0);equal_inputs(cpu,changed)
    # Advancing online state cannot mutate previously built inputs.
    observation(stream,frame+3,0);after,_=prepare(stream,frame,0);equal_inputs(cpu,after)
    # The test must be sensitive to genuine past input changes.
    altered=copy.deepcopy(stream.index);altered['frames'][frame]['can']['yawRate']+=.1
    past=CausalClip(root/'tr-10206-town',index=altered);different,_=prepare(past,frame,0)
    assert not torch.equal(cpu['transform'],different['transform'])
    model=Reconstructor().cuda();optimizer=torch.optim.Adam(model.parameters(),lr=1e-4);assert not optimizer.state
    capture=Activations(model);layers=[[],[],[]];tasks=[];sky_grad=far_grad=0.
    try:
        for j,(name,f) in enumerate([('tr-10206-town',44),('tr-10207-city',50)]):
            source=CausalClip(root/name);inputs,info=prepare(source,f,0);data=device(inputs)
            g,aux=model(data);selected=sample_members(prepare_members(dict(kind=inputs['kind'],group=inputs['query_group'])),j).cuda()
            for i,h in enumerate(capture.values):layers[i].append(h[selected])
            capture.values.clear();target=target_to_device(observation(source,f,0),'cuda')
            loss,_=image_loss(g,data,target);tasks.append(loss)
        anna=alignment_loss([torch.cat(h) for h in layers],torch.Generator(device='cuda').manual_seed(1),ks=(128,25,5))
        loss=torch.stack(tasks).mean()+.3*anna;loss.backward()
        sky_grad=float(model.background_head[-1].weight.grad.abs().sum());far_grad=float(model.far_head[-1].weight.grad.abs().sum())
        assert sky_grad>0 and far_grad>0
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
    finally:capture.close()
    del tasks,layers,loss,g,aux,anna
    review=save_review(OUT/'initial-with-one-test-update',model,device(cpu))
    result=dict(passed=True,future_rgb_can_detection_poison_invariant=True,offline_poses_tracks_unused=True,
                heldout_rgb_access_forbidden=True,future_lidar_access_forbidden=True,snapshots_immutable_after_future_targets=True,
                past_can_changes_inputs=True,paired_rgb_anna_update=True,sky_gradient=sky_grad,far_gradient=far_grad,
                parameters=sum(p.numel() for p in model.parameters()),peak_gpu_gb=torch.cuda.max_memory_allocated()/1e9,
                review=review,limits='CAN-only drift, detector proposal errors and novel-view quality remain to be evaluated.')
    (OUT/'checks.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)


if __name__=='__main__':main()
