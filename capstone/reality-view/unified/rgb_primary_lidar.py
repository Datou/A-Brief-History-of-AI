"""Optional position-only LiDAR step with transactional RGB/chase guards.

No occupancy/opacity/scale objective, no free-space carving, no no-return penalty.
The independent RGB+ANNA baseline NEVER calls this update. Guards bound local
drift on sampled training views, not global quality or unobserved-view accuracy.
"""
import torch
from torch.nn import functional as F

from chase import predict
from model import world
from rgb_objective import image_loss


def trusted_surface_loss(gaussians,data,reliable):
    means,quats=world(gaussians,data['transform'])
    scales=gaussians['scales'].detach();q=quats.detach()
    axis=F.one_hot(scales.argmin(-1),3).float();u=q[:,1:];w=q[:,:1]
    normal=(axis+2*w*torch.cross(u,axis,dim=-1)+2*torch.cross(u,torch.cross(u,axis,dim=-1),dim=-1)).detach()
    kinds=data['kind'][gaussians['group']]
    support=torch.cat([torch.zeros(len(data['context_xyz']),device=means.device,dtype=torch.bool),reliable])
    assert len(support)<=len(means)
    support=F.pad(support,(0,len(means)-len(support)),value=False)  # Far/background never get LiDAR position updates.
    end,sigma,classes=data['ray_end'],data['ray_sigma'],data['ray_kind']
    direction=F.normalize(end-data['ray_origin'],dim=-1)
    losses=[];counts={};residuals=[]
    for cls in (1,2,3,4):
        rays=(classes==cls).nonzero()[:,0];nodes=((kinds==cls)&support).nonzero()[:,0]
        counts[str(cls)]=0
        if not len(rays) or not len(nodes):continue
        with torch.no_grad():
            distance=torch.cdist(end[rays],means[nodes])
            dist,index=distance.min(-1);chosen=nodes[index]
            cosine=(normal[chosen]*direction[rays]).sum(-1).abs()
            keep=(dist<.35+3*sigma[rays])&(cosine>.25)&torch.isfinite(dist)
            rays,chosen,cosine=rays[keep],chosen[keep],cosine[keep]
        counts[str(cls)]=len(rays)
        if not len(rays):continue
        # Tangential sampling gaps do not demand more/denser Gaussians. Only
        # signed surface distance outside sensor uncertainty moves positions.
        signed=((end[rays]-means[chosen])*normal[chosen]).sum(-1)
        excess=(signed.abs()-3*sigma[rays]).clamp_min(0)
        confidence=cosine.square()/(1+(sigma[rays]/.08).square())
        losses.append((confidence*F.smooth_l1_loss(excess,torch.zeros_like(excess),beta=.05,reduction='none')).mean())
        residuals.append(excess.detach().mean())
    loss=torch.stack(losses).mean() if losses else means.sum()*0
    return loss,dict(eligible=counts,excess_m=float(torch.stack(residuals).mean()) if residuals else 0.)


def rgb_guard(before,after):
    failures=[]
    for key,value in before.items():
        if key.endswith('_l1') and after[key]>value+1e-4:failures.append(key)
        if key.endswith('_class_alpha') and after[key]<value-.001:failures.append(key)
    return failures


def chase_guard(before,after):
    failures=[];values={}
    for cls in range(4):
        mask=before[3][...,cls]>.2
        if not mask.any():continue
        drift=(after[0][mask]-before[0][mask]).abs().mean()
        drop=(before[3][...,cls][mask]-after[3][...,cls][mask]).clamp_min(0).mean()
        values[str(cls+1)]=dict(rgb_drift=float(drift),ownership_drop=float(drop))
        if drift>(.003 if cls==0 else .005) or drop>.01:failures.append(str(cls+1))
    return failures,values


def guarded_step(model,examples,step_size=.002,max_attempts=4):
    """examples=(device data, observed RGB target, sparse chase camera), two clips.

    Rejected proposals restore every position tensor in finally, and never touch
    Adam state. Acceptance also requires lower LiDAR loss and <=2cm query motion.
    """
    params=list(model.position.parameters());original=[p.detach().clone() for p in params]
    cached=[];losses=[];accepted=False;attempt_log=[]
    try:
        for data,target,destination in examples:
            with torch.no_grad():
                base,aux=model(data);photo,values=image_loss(base,data,target)
                chase=predict(base,data,destination)
            candidate=model.candidate(data,base,aux)
            loss,info=trusted_surface_loss(candidate,data,aux['reliable'])
            losses.append(loss);cached.append((data,target,destination,base,aux,float(photo),values,chase,info))
        loss=torch.stack(losses).mean();baseline=float(loss.detach())
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite trusted LiDAR objective')
        if baseline<=1e-10:return dict(accepted=False,reason='inside uncertainty or no trusted correspondence',loss=baseline)
        gradients=torch.autograd.grad(loss,params)
        norm=torch.sqrt(sum(g.square().sum() for g in gradients))
        if not torch.isfinite(norm):raise FloatingPointError('Nonfinite trusted LiDAR gradient')
        if norm<1e-12:return dict(accepted=False,reason='zero position gradient',loss=baseline)
        for attempt in range(max_attempts):
            rate=step_size*(.5**attempt)/float(norm)
            with torch.no_grad():
                for p,start,gradient in zip(params,original,gradients,strict=True):p.copy_(start-rate*gradient)
                failures=[];next_losses=[];checks=[]
                for data,target,destination,base,aux,photo,values,chase,info in cached:
                    candidate=model.candidate(data,base,aux)
                    movement=(candidate['means']-base['means']).norm(dim=-1).max()
                    new_photo,new_values=image_loss(candidate,data,target)
                    new_chase=predict(candidate,data,destination)
                    bad_chase,chase_values=chase_guard(chase,new_chase)
                    bad_rgb=rgb_guard(values,new_values)
                    new_loss,_=trusted_surface_loss(candidate,data,aux['reliable']);next_losses.append(float(new_loss))
                    if not torch.isfinite(new_photo) or not torch.isfinite(new_loss) or not all(torch.isfinite(t).all() for t in new_chase):
                        raise FloatingPointError('Nonfinite geometry proposal rendering; rolling back')
                    if movement>.02:failures.append('movement')
                    if float(new_photo)>photo+1e-4:failures.append('RGB objective')
                    failures.extend(bad_rgb);failures.extend('chase '+c for c in bad_chase)
                    checks.append(dict(movement_m=float(movement),rgb_before=values,rgb_after=new_values,chase=chase_values,correspondences=info))
                new_geometry=sum(next_losses)/len(next_losses)
                if new_geometry>=baseline:failures.append('geometry did not improve')
                attempt_log.append(dict(attempt=attempt,geometry=new_geometry,failures=failures,checks=checks))
                if not failures:accepted=True;break
        return dict(accepted=accepted,geometry_before=baseline,gradient_norm=float(norm),attempts=attempt_log)
    finally:
        if not accepted:
            with torch.no_grad():
                for p,start in zip(params,original,strict=True):p.copy_(start)
