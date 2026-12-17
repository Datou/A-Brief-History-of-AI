"""Check RGB gradients beyond LiDAR coverage, query independence and true-ray loss."""
import json
from pathlib import Path

import numpy as np
import torch

from anna import alignment_loss
from anna_model import Activations
from data import fingerprint
from fast_sampling import prepare_members,sample_members
from model import target_to_device
from rgb_data import prepare,device
from rgb_model import Reconstructor
from rgb_objective import image_loss,geometry_loss
from train import read_episode


def main():
    torch.set_num_threads(2);torch.manual_seed(91211)
    manifest=json.loads(Path('C:/Users/doggi/.codex/data/reality-rgb-reviewed-cache-20261207/manifest.json').read_text())
    rows=[next(r for r in manifest['episodes'] if (r['clip'],r['frame'])==key)
          for key in [('tr-10206-town',47),('te-9506-town',5)]]
    raws=[read_episode(r) for r in rows];prepared=[prepare(raw) for raw in raws]
    for raw,(cpu,meta) in zip(raws,prepared):
        assert raw['frame'] not in meta['source_frames']
        assert all(f in raw['source_frames'] for f in meta['source_frames'])
        assert len(cpu['anchors'])==meta['road_queries']+meta['actor_queries']
        assert cpu['query_code'].max()<865 and torch.isfinite(cpu['anchors']).all()
        assert all(cpu['source_alive'].any(0)), 'Do not drop a component when choosing RGB source times'
    # A change in held-out RGB cannot alter generated source features/queries.
    changed=dict(raws[0],targets=[dict(t,rgb=torch.zeros_like(t['rgb'])) for t in raws[0]['targets']])
    alternate,_=prepare(changed)
    for key in ('anchors','source_image','source_view','source_transform','source_depth'):
        assert torch.equal(prepared[0][0][key],alternate[key]),key
    model=Reconstructor().cuda();initial={k:v.clone() for k,v in model.state_dict().items()}
    data=device(prepared[0][0]);g,_=model(data)
    # No LiDAR return must not erase query generation or prevent RGB sampling.
    no_hits=dict(data,source_depth=torch.full_like(data['source_depth'],float('inf')))
    with torch.no_grad():
        without,aux=model(no_hits)
        assert len(without['means'])==len(g['means']) and (aux['observed']>0).any()
    # Exact dependency isolation on CPU avoids CUDA scatter/kernel rounding noise.
    cpu_model=Reconstructor();cpu_model.load_state_dict(initial,strict=True)
    cpu=prepared[0][0]
    with torch.no_grad():
        same,_=cpu_model(cpu)
        changed_rays,_=cpu_model(dict(cpu,ray_end=torch.zeros_like(cpu['ray_end']),ray_sigma=cpu['ray_sigma']*10))
        for key in same:torch.testing.assert_close(same[key],changed_rays[key],rtol=0,atol=0)
    del cpu_model,same,changed_rays
    observed=target_to_device(raws[0]['targets'][0],'cuda')
    observed['rgb']=observed['rgb'].float().requires_grad_(True)
    loss,_=image_loss(g,data,observed)
    gt_gradient=torch.autograd.grad(loss,observed['rgb'],retain_graph=True)[0]
    unknown=observed['kind']==0
    assert unknown.any() and gt_gradient[unknown].abs().sum()>0, 'RGB outside LiDAR labels must be supervised'
    unknown_gradient=float(gt_gradient[unknown].abs().sum())
    del g,loss
    # Full paired objective with all ANNA layers active; one real fresh Adam update.
    opt=torch.optim.Adam(model.parameters(),lr=1e-4);assert not opt.state
    capture=Activations(model);features=[[],[],[]];tasks=[]
    try:
        for j,(raw,(cpu,_)) in enumerate(zip(raws,prepared)):
            data=device(cpu);g,_=model(data)
            selected=sample_members(prepare_members(dict(kind=cpu['kind'],group=cpu['query_group'])),100+j).cuda()
            for i,h in enumerate(capture.values):features[i].append(h[selected])
            capture.values.clear()
            cam=max(range(6),key=lambda k:int((raw['targets'][k]['kind']>=2).sum()))
            photo,_=image_loss(g,data,target_to_device(raw['targets'][cam],'cuda'));geo,_=geometry_loss(g,data)
            tasks.append(photo+geo)
        reg=alignment_loss([torch.cat(h) for h in features],torch.Generator(device='cuda').manual_seed(3),ks=(128,25,5))
        total=torch.stack(tasks).mean()+.3*reg;assert torch.isfinite(total)
        total.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
    finally:capture.close()
    assert any(not torch.equal(v,initial[k]) for k,v in model.state_dict().items())
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.image1.parameters()),'Full image encoder must learn'
    # Analytic geometric sanity: actual hit at 2m, wrong opaque surface before it.
    def synthetic(z):
        return dict(means=torch.tensor([[0.,0.,z]],device='cuda'),quats=torch.tensor([[1.,0.,0.,0.]],device='cuda'),
                    scales=torch.full((1,3),.08,device='cuda'),opacities=torch.tensor([.8],device='cuda'),group=torch.zeros(1,device='cuda',dtype=torch.long))
    tiny=dict(transform=torch.eye(4,device='cuda')[None],kind=torch.tensor([1],device='cuda'),ray_end=torch.tensor([[0.,0.,2.]],device='cuda'),
              ray_origin=torch.zeros(3,device='cuda'),ray_sigma=torch.tensor([.03],device='cuda'),ray_kind=torch.tensor([1],device='cuda'))
    good,_=geometry_loss(synthetic(2.),tiny);bad,_=geometry_loss(synthetic(.7),tiny);assert bad>good
    result=dict(passed=True,parameters=sum(p.numel() for p in model.parameters()),source_target_rgb_isolation=True,
                unknown_rgb_target_gradient=unknown_gradient,no_return_query_count_preserved=True,target_rays_not_model_inputs=True,
                full_rgb_cnn_gradient=True,finite_paired_anna_update=True,geometry_good=float(good),geometry_bad=float(bad),
                peak_gpu_mb=torch.cuda.max_memory_allocated()/1024**2)
    out=Path('D:/brilliant/out/check/anna-rgb-geometry-20261211');out.mkdir(exist_ok=True)
    (out/'checks.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
