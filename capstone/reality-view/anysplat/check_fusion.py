"""Match reference fusion values/gradients and verify repeat determinism on CUDA."""
from runtime import load_base
import torch
from torch_scatter import scatter_add,scatter_max
from fusion import voxel_fusion

torch.set_num_threads(1);torch.manual_seed(71)
points=torch.randn(2,3,8,9,device='cuda',dtype=torch.float64,requires_grad=True)*.07
feat=torch.randn(2,7,8,9,device='cuda',dtype=torch.float64,requires_grad=True)
conf=torch.randn(2,8,9,device='cuda',dtype=torch.float64,requires_grad=True)
p=points.permute(0,2,3,1).flatten(0,2);f=feat.permute(0,2,3,1).flatten(0,2)
_,idx=torch.unique((p/.1).round().int(),dim=0,return_inverse=True)
flat=conf.flatten();maximum,_=scatter_max(flat,idx,dim=0);e=(flat-maximum[idx]).exp()
w=(e/(scatter_add(e,idx,dim=0)[idx]+1e-6))[:,None]
old=(scatter_add(p*w,idx,dim=0),scatter_add(f*w,idx,dim=0))
new=voxel_fusion(feat,points,.1,conf)
assert all(torch.allclose(a,b,atol=1e-12,rtol=1e-10) for a,b in zip(old,new))
go=torch.autograd.grad(sum(x.square().sum() for x in old),(feat,points,conf),retain_graph=True)
gn=torch.autograd.grad(sum(x.square().sum() for x in new),(feat,points,conf))
assert all(torch.allclose(a,b,atol=1e-10,rtol=1e-8) for a,b in zip(go,gn))
for _ in range(5):
    again=voxel_fusion(feat,points,.1,conf)
    assert all(torch.equal(a,b) for a,b in zip(new,again))
print('PASS reference values/gradients and stable CUDA repeat; no weight or sample changes')
