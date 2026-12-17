"""Round-trip measured rays, pure rotation, and dependency restoration checks."""
from runtime import load_base  # Initialize isolated official imports; no model is instantiated.
import torch
from calibrated import fixed_geometry,geometry
from src.model.encoder import anysplat as encoder_module
from src.model.encoder.vggt.utils.geometry import batchify_unproject_depth_map_to_point_map

torch.set_num_threads(1)
angle=torch.tensor(.8);c,s=angle.cos(),angle.sin()
R=torch.stack([torch.stack([c,torch.tensor(0.),s]),torch.tensor([0.,1.,0.]),torch.stack([-s,torch.tensor(0.),c])])
c2e=torch.eye(4).repeat(1,2,1,1);c2e[0,1,:3,:3]=R;c2e[0,:,:3,3]=torch.tensor([.4,.2,1.5])
K=torch.tensor([[20.,0.,7.],[0.,21.,7.],[0.,0.,1.]]).repeat(1,2,1,1)
sample=dict(c2e=c2e,K=K,image=torch.zeros(1,2,3,14,14))
c2w,w2c,intr=geometry(sample)
assert torch.allclose(c2w[0,:,:3,3],torch.zeros(2,3),atol=1e-6)
assert torch.allclose(c2w[0,1,:3,:3],R,atol=1e-6)
depth=torch.full((1,2,14,14,1),4.,requires_grad=True)
world=batchify_unproject_depth_map_to_point_map(depth,w2c,intr)
pc=world@w2c[...,:3].transpose(-1,-2).unsqueeze(2)+w2c[...,3].unsqueeze(2).unsqueeze(2)
uv=pc[...,:2]/pc[...,2:]*intr[...,:2,:2].diagonal(dim1=-2,dim2=-1).unsqueeze(2).unsqueeze(2)+intr[...,:2,2].unsqueeze(2).unsqueeze(2)
y,x=torch.meshgrid(torch.arange(14),torch.arange(14),indexing='ij')
assert torch.allclose(uv[...,0],x.float().expand(1,2,14,14),atol=1e-5)
assert torch.allclose(uv[...,1],y.float().expand(1,2,14,14),atol=1e-5)
world.square().mean().backward();assert depth.grad.isfinite().all() and depth.grad.norm()>0
original=encoder_module.pose_encoding_to_extri_intri
try:
    with fixed_geometry(sample):
        a,b=encoder_module.pose_encoding_to_extri_intri(torch.zeros(1,2,9,dtype=torch.bfloat16),(14,14))
        assert a.dtype==b.dtype==torch.float32
        assert torch.equal(a,w2c) and torch.equal(b,K)
        raise RuntimeError('check exception restoration')
except RuntimeError:
    pass
assert encoder_module.pose_encoding_to_extri_intri is original
print('PASS calibrated rays roundtrip, pure rotation/no invented baseline, depth gradients, exception restoration')
