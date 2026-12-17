"""Adversarial mathematical checks for per-camera physical scale alignment."""
import torch
import runtime  # pinned upstream imports for the camera geometry check
from metric import normalize_depth, before_gaussians
from calibrated import geometry

torch.set_num_threads(1)
torch.manual_seed(12)
measured=3+torch.rand(1,2,8,9,dtype=torch.float64)*20
raw=(measured/torch.tensor([17.,670.])[None,:,None,None]).requires_grad_()
unit=10.36633014678955
z,s,n=normalize_depth(raw,measured,unit)
assert torch.allclose(z*unit,measured,atol=1e-10)
assert torch.allclose(s,torch.tensor([[17.,670.]],dtype=s.dtype))
scaled=raw*torch.tensor([.03,120.])[None,:,None,None]
again,_,_=normalize_depth(scaled,measured,unit)
assert torch.allclose(z,again,atol=1e-12)
distorted=(raw.detach()*torch.linspace(.9,1.1,72).reshape(1,1,8,9)).requires_grad_()
prediction,_,_=normalize_depth(distorted,measured,unit)
loss=(prediction*unit-measured).square().mean();grad=torch.autograd.grad(loss,distorted)[0]
assert torch.isfinite(grad).all() and grad.abs().sum()>0
# A pure gauge perturbation has no physical/rendering signal in either camera.
gauge=torch.ones(1,2,1,1,dtype=torch.float64,requires_grad=True)
aligned,_,_=normalize_depth(distorted.detach()*gauge,measured,unit)
g=torch.autograd.grad((aligned*unit-measured).square().mean(),gauge)[0]
assert g.abs().max()<1e-8
for bad in [torch.zeros_like(measured),torch.full_like(measured,float('nan'))]:
 try:normalize_depth(bad,measured,unit)
 except ValueError:pass
 else:raise AssertionError('Invalid prediction accepted')
try:normalize_depth(raw,torch.full_like(measured,float('inf')),unit)
except ValueError:pass
else:raise AssertionError('Unmeasured camera accepted')
class Head(torch.nn.Module):
 def forward(self):return raw[...,None],torch.ones_like(raw)
class Encoder:depth_head=Head()
encoder=Encoder();original=encoder.depth_head()
try:
 with before_gaussians(encoder,measured,unit):
  depth,confidence=encoder.depth_head()
  assert torch.allclose(depth[...,0]*unit,measured)
  assert torch.equal(confidence,original[1])
  raise RuntimeError('Injected encoder failure')
except RuntimeError:pass
assert torch.equal(encoder.depth_head()[0],original[0])
camera=torch.eye(4,dtype=torch.float64).repeat(1,2,1,1);camera[0,1,0,3]=.6
sample=dict(c2e=camera,K=torch.eye(3))
pose,_,_=geometry(sample,unit)
assert abs(float(pose[0,1,0,3]*unit)-.6)<1e-12
print('PASS per-view gauge invariance, physical alignment, shape gradients, invalid/missing rays, hook exception recovery, translated-camera units')
