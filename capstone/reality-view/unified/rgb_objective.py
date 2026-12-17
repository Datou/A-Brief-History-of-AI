"""Dense RGB supervision and uncertainty-aware actual-ray geometry proxies.

LiDAR loss uses metric endpoints/free samples in 3D, not expected camera depth.
Local Gaussian occupancy is a geometric proxy, NOT an exact LiDAR renderer.
Unknown/no-return/behind-hit space is never declared empty.
"""
import torch

from model import render,world


def image_loss(gaussians,data,target,actor_coverage=0.):
    rgb,_,_,ownership=render(gaussians,data,target)
    gt=target['rgb'].float()/255.
    error=(rgb-gt).abs().mean(-1)
    # Full RGB participates even where there is no projected LiDAR measurement.
    total=.5*error.mean()
    values={'full_rgb_l1':float(error.detach().mean())}
    for cls,name,weight in [(1,'ground',1.),(2,'vehicle',2.),(3,'motorcycle',2.),(4,'pedestrian',2.)]:
        mask=target['kind']==cls
        if not mask.any():continue
        squared=(rgb-gt).square().mean(-1)
        total=total+weight*(.5*error[mask].mean()+squared[mask].mean())
        values[name+'_l1']=float(error[mask].detach().mean())
        values[name+'_class_alpha']=float(ownership[...,cls-1][mask].detach().mean())
        if cls>=2 and actor_coverage:
            total=total+actor_coverage*(-ownership[...,cls-1][mask].clamp_min(.01).log()).mean()
        if cls==1:
            marking=mask&(gt.min(-1).values>.72)&((gt.max(-1).values-gt.min(-1).values)<.08)
            if marking.sum()>=8:
                total=total+error[marking].mean();values['marking_l1']=float(error[marking].detach().mean())
    edge=rgb.new_zeros(())
    for axis in (0,1):
        a,b=(rgb[1:],rgb[:-1]) if axis==0 else (rgb[:,1:],rgb[:,:-1])
        c,d=(gt[1:],gt[:-1]) if axis==0 else (gt[:,1:],gt[:,:-1])
        difference=((a-b)-(c-d)).abs().mean()
        total=total+.1*difference;edge=edge+.5*difference
    values['edge_l1']=float(edge.detach())
    return total,values


def occupancy(points,sigma,means,quats,scales,opacity,kind=None,query_kind=None):
    pieces=[]
    for start in range(0,len(points),128):
        p=points[start:start+128];s=sigma[start:start+128]
        with torch.no_grad():
            distance=torch.cdist(p,means)
            if kind is not None:
                distance=distance.masked_fill(kind[None]!=query_kind[start:start+128,None],1e6)
            nearest=distance.topk(min(16,len(means)),largest=False).indices
        delta=p[:,None]-means[nearest];q=quats[nearest]
        u=q[...,1:];w=q[...,:1]
        local=delta-2*w*torch.cross(u,delta,dim=-1)+2*torch.cross(u,torch.cross(u,delta,dim=-1),dim=-1)
        variance=scales[nearest].square()+s[:,None,None].square()
        kernel=torch.exp(-.5*(local.square()/variance.clamp_min(1e-6)).sum(-1))
        contribution=(opacity[nearest]*kernel).clamp(0,.999)
        if kind is not None:
            contribution=contribution*(kind[nearest]==query_kind[start:start+128,None])
        pieces.append(1-torch.exp(torch.log1p(-contribution).sum(-1)))
    return torch.cat(pieces)


def geometry_loss(gaussians,data):
    endpoints,origin=data['ray_end'],data['ray_origin'];sigma=data['ray_sigma'];classes=data['ray_kind']
    if not len(endpoints):raise ValueError('No reliable measured rays for geometry')
    means,quats=world(gaussians,data['transform'])
    kinds=data['kind'][gaussians['group']]
    hit=occupancy(endpoints,sigma,means,quats,gaussians['scales'],gaussians['opacities'],kinds,classes)
    direction=endpoints-origin;length=direction.norm(dim=-1)
    fractions=endpoints.new_tensor([.2,.5,.8])
    # Keep a positive metric margin before each known hit, never sample behind it.
    stop=(length-.25-3*sigma).clamp_min(.1)
    free=origin+direction[:,None]/length[:,None,None].clamp_min(1e-6)*(stop[:,None]*fractions)[...,None]
    empty=occupancy(free.reshape(-1,3),sigma.repeat_interleave(3),means,quats,gaussians['scales'],gaussians['opacities']).reshape(-1,3)
    confidence=1/(1+(sigma/.08).square())
    losses=[]
    for cls in (1,2,3,4):
        mask=classes==cls
        if mask.any():
            positive=-(hit[mask].clamp_min(1e-5)).log()
            negative=-torch.log1p(-empty[mask].clamp_max(.9999)).mean(-1)
            losses.append((confidence[mask]*(.08*positive+.04*negative)).mean())
    loss=torch.stack(losses).mean()
    return loss,dict(hit_occupancy=float(hit.detach().mean()),free_occupancy=float(empty.detach().mean()),geometry=float(loss.detach()))
