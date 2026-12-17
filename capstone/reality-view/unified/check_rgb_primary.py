"""Check new RGB generator, position-only gradients and exact proposal rollback."""
import argparse
import json
from pathlib import Path

import torch
from anna import alignment_loss
from anna_model import Activations
from data import fingerprint
from fast_sampling import prepare_members,sample_members
from model import target_to_device,world
from rgb_data import prepare,device
from rgb_primary_model import Reconstructor
from rgb_primary_lidar import trusted_surface_loss,guarded_step
from rgb_objective import image_loss
from chase import target as chase_target
from train import read_episode,verify_sensors

OUT=Path('D:/brilliant/out/check/anna-rgb-primary-20261211')
MANIFEST=Path('C:/Users/doggi/.codex/data/reality-rgb-reviewed-cache-20261207/manifest.json')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data-shard',type=int);args=ap.parse_args()
    torch.set_num_threads(4);torch.manual_seed(91212);OUT.mkdir(exist_ok=True,parents=True)
    rows=json.loads(MANIFEST.read_text())['episodes'];verified={}
    if args.data_shard is not None:
        assert 0<=args.data_shard<4
        count=0
        for row in rows[args.data_shard::4]:
            raw=read_episode(row,verified_sensors=verified);cpu,meta=prepare(raw,image_size=(480,288),actor_resolution=20)
            assert raw['frame'] not in meta['source_frames'] and set(meta['source_frames'])<=set(raw['source_frames'])
            assert len(cpu['anchors'])==meta['road_queries']+meta['actor_queries']
            assert meta['actor_queries']==2400*int((cpu['kind']>=2).sum())
            assert all(cpu['source_alive'].any(0)) and cpu['query_code'].max()<=2400
            assert cpu['source_image'].shape[1:]==(288,480,3)
            for key in ['anchors','source_image','source_view','source_transform','dims','ray_end','ray_sigma']:
                assert torch.isfinite(cpu[key]).all(),(row['path'],key)
            count+=1
        verify_sensors(verified)
        result=dict(passed=True,shard=args.data_shard,windows=count,manifest_sha=fingerprint(MANIFEST))
        (OUT/f'data-check-{args.data_shard}.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
        return
    chosen=[next(r for r in rows if (r['clip'],r['frame'])==key) for key in [('tr-10206-town',47),('te-9506-town',5)]]
    loaded=[(raw,*prepare(raw,image_size=(480,288),actor_resolution=20)) for raw in [read_episode(r,verified_sensors=verified) for r in chosen]]
    # Exact CPU input isolation: ray/depth labels must have no forward path.
    model=Reconstructor();cpu=loaded[0][1]
    with torch.no_grad():
        original,_=model(cpu)
        changed,_=model(dict(cpu,source_depth=torch.zeros_like(cpu['source_depth']),ray_end=cpu['ray_end']*0,ray_sigma=cpu['ray_sigma']*100))
        for key in original:torch.testing.assert_close(original[key],changed[key],rtol=0,atol=0)
    altered=dict(loaded[0][0],targets=[dict(t,rgb=torch.zeros_like(t['rgb'])) for t in loaded[0][0]['targets']])
    same,_=prepare(altered,image_size=(480,288),actor_resolution=20)
    for key in ['anchors','source_image','source_view','source_transform']:assert torch.equal(cpu[key],same[key]),key
    initial={k:v.clone() for k,v in model.state_dict().items()};model=model.cuda()
    data=device(cpu);target=target_to_device(loaded[0][0]['targets'][0],'cuda')
    target['rgb']=target['rgb'].float().requires_grad_(True)
    g,_=model(data);photo,_=image_loss(g,data,target)
    gradient=torch.autograd.grad(photo,target['rgb'])[0];unknown=target['kind']==0
    assert unknown.any() and gradient[unknown].abs().sum()>0
    unknown_gradient=float(gradient[unknown].abs().sum())
    del photo,g,gradient
    # Real paired full-ANNA backward and Adam update from empty state.
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-4);assert not optimizer.state
    capture=Activations(model);layers=[[],[],[]];tasks=[]
    try:
        for j,(raw,cpu,_) in enumerate(loaded):
            data=device(cpu);g,_=model(data)
            selected=sample_members(prepare_members(dict(kind=cpu['kind'],group=cpu['query_group'])),j).cuda()
            for i,h in enumerate(capture.values):layers[i].append(h[selected])
            capture.values.clear()
            cam=max(range(6),key=lambda k:int((raw['targets'][k]['kind']>=2).sum()))
            photo,_=image_loss(g,data,target_to_device(raw['targets'][cam],'cuda'));tasks.append(photo)
        reg=alignment_loss([torch.cat(h) for h in layers],torch.Generator(device='cuda').manual_seed(7),ks=(128,25,5))
        loss=torch.stack(tasks).mean()+.3*reg;assert torch.isfinite(loss)
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
    finally:capture.close()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.image1.parameters())
    assert any(not torch.equal(v.cpu(),initial[k]) for k,v in model.state_dict().items())
    del layers,tasks,loss,reg,g,photo
    # Use a fresh analytic displaced return at a reliably observed ROAD query.
    # Synthetic origin is for this gradient/transaction fixture only, never training.
    model=Reconstructor().cuda();data=device(loaded[0][1]);raw=loaded[0][0]
    with torch.no_grad():
        base,aux=model(data);means,_=world(base,data['transform'])
        ids=((data['query_kind']==1)&aux['reliable']).nonzero()[:,0];assert len(ids)
        index=len(data['context_xyz'])+ids[len(ids)//2]
        endpoint=means[index:index+1]+means.new_tensor([0.,0.,.2])
        fixture=dict(data,ray_end=endpoint,ray_origin=endpoint[0]+means.new_tensor([0.,0.,2.]),
                     ray_sigma=means.new_tensor([.01]),ray_kind=torch.tensor([1],device='cuda'))
    candidate=model.candidate(fixture,base,aux);geo,info=trusted_surface_loss(candidate,fixture,aux['reliable'])
    assert geo>0 and info['eligible']['1']>0
    geo.backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.position.parameters())
    assert all(p.grad is None for name,p in model.named_parameters() if not name.startswith('position.'))
    snapshot={k:v.clone() for k,v in model.state_dict().items()}
    destination,_=chase_target(raw);target=target_to_device(raw['targets'][0],'cuda')
    rejected=guarded_step(model,[(fixture,target,destination)],step_size=1000.,max_attempts=1)
    assert not rejected['accepted'] and rejected['attempts']
    for key,v in model.state_dict().items():assert torch.equal(v,snapshot[key]),key
    accepted=guarded_step(model,[(fixture,target,destination)],step_size=1e-5,max_attempts=4)
    assert accepted['accepted'],accepted
    assert any(not torch.equal(v,snapshot[k]) for k,v in model.state_dict().items() if k.startswith('position.'))
    for key,v in model.state_dict().items():
        if not key.startswith('position.'):assert torch.equal(v,snapshot[key]),key
    # An exception AFTER a proposal changes parameters must restore them too.
    from unittest.mock import patch
    import rgb_primary_lidar
    snapshot={k:v.clone() for k,v in model.state_dict().items()};real_loss=rgb_primary_lidar.image_loss;calls=[0]
    def fail_after_proposal(*args):
        calls[0]+=1
        if calls[0]==2:raise RuntimeError('injected candidate rendering failure')
        return real_loss(*args)
    try:
        with patch('rgb_primary_lidar.image_loss',fail_after_proposal):
            guarded_step(model,[(fixture,target,destination)],step_size=1e-5)
        raise AssertionError('Expected exception must propagate')
    except RuntimeError as error:
        assert str(error)=='injected candidate rendering failure'
    for key,v in model.state_dict().items():assert torch.equal(v,snapshot[key]),key
    verify_sensors(verified)
    result=dict(passed=True,parameters=sum(p.numel() for p in model.parameters()),full_paired_anna_update=True,
                lidar_depth_and_target_ray_input_isolation=True,target_rgb_isolation=True,unknown_rgb_gradient=unknown_gradient,
                position_only_geometry_gradient=True,rejected_update_exact_rollback=True,accepted_update_only_position=True,
                exceptional_update_exact_rollback=True,
                rejected_proposal=rejected,accepted_proposal=accepted,peak_gpu_gb=torch.cuda.max_memory_allocated()/1e9)
    (OUT/'checks.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)


if __name__=='__main__':main()
