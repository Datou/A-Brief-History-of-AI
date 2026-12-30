"""Accelerated runtime for the frozen layered renderer. No replay or labels."""
from functools import lru_cache
import cv2
import numpy as np
import torch
from shared_model import features,orbit,rays,project,cuda,F
from shared_display import object_bounds,narrow_shafts
from shared_layers import volume_guard
from shared_eval import icon,rgb

def gpu(a):
    return torch.as_tensor(a,device='cuda')

@lru_cache(maxsize=64)
def rig(yaw):
    q=orbit(yaw)
    avatar,z=icon(yaw)
    full=np.isfinite(z)
    size=max(cv2.boundingRect(full.astype(np.uint8))[2:])
    radius=int(np.ceil(.78*size))
    far=cv2.dilate(np.where(full,z,0),np.ones((2*radius+1,)*2,np.uint8))
    outside=cv2.distanceTransform((~full).astype(np.uint8),cv2.DIST_L2,5)
    a=np.clip((radius-outside)/max(1,.24*size),0,1)
    eye=q[0][:3,3]
    ray=rays(q)
    xyz=eye+ray*((eye[2]-.05)/(-ray[...,2:]).clamp_min(.001))
    near=xyz[...,:2].norm(dim=-1)<5.5
    return q,gpu(avatar),gpu(z),gpu(far),gpu(a*a*(3-2*a)),near,int(full.sum())

def pavement(x,near):
    # The ground plane and its visibility are invariant to the display cut.
    # Both renders can share the entire pull-push interpolation.
    valid=x[14]>.5
    hole=near&~valid
    use=(F.max_pool2d(hole.float()[None],7,1,3)[0]>.5)&near
    v=torch.cat((x[:3]*valid,x[14:15])).permute(1,2,0).contiguous().cpu().numpy()
    levels=[v]
    for _ in range(6): levels.append(cv2.pyrDown(levels[-1]))
    last=levels[-1]
    interp=last[:,:,:3]/last[:,:,3:].clip(1.e-6)
    for level in reversed(levels[1:-1]):
        up=cv2.pyrUp(interp,dstsize=(level.shape[1],level.shape[0]))
        r,g,b,w=cv2.split(level)
        inv=1-w
        interp=cv2.add(cv2.merge([r,g,b]),cv2.multiply(cv2.merge([inv,inv,inv]),up))
    up=cv2.pyrUp(interp,dstsize=(v.shape[1],v.shape[0]))
    ground=torch.where(hole[...,None],gpu(up),x[:3].permute(1,2,0))
    return use,(255*ground).round().clamp(0,255).byte()

def combine(net,x,z,ez,avatar,road):
    use,ground=road
    mask=use&(x[13]<.5)&(F.max_pool2d(x[18:19],11,1,5)[0]<.5)
    image=torch.where(mask[...,None],ground,rgb(net,x))
    return torch.where((ez<z)[...,None],avatar,image)

class FastScene:
    """Prepare once per sensor packet, then query changing camera angles."""
    query=staticmethod(features)
    compose=staticmethod(combine)
    @torch.inference_mode()
    def __init__(self,state,net):
        self.state=state
        self.net=net
        self.protected=volume_guard(state['points'],object_bounds(state))

    @torch.inference_mode()
    def render(self,yaw):
        q,avatar,ez,far,fade,near,area=rig(yaw)
        x,z,dyn=self.query(self.state,q)
        road=pavement(x,near)
        normal=self.compose(self.net,x,z,ez,avatar,road)
        labels=(x[19]*10).round().byte()
        possible=((labels>=7)&(z<ez)&ez.isfinite())
        if not possible.any(): return normal,normal,0
        shaft=torch.zeros_like(dyn)
        if (labels==7).any():
            shaft=gpu(narrow_shafts(labels.cpu().numpy(),(x[17]*8).cpu().numpy(),
                         x[3:6].permute(1,2,0).cpu().numpy()))
        static=(labels>=8)|shaft
        front=possible&static
        if not front.any(): return normal,normal,0
        candidate=static&(z<far)&(fade>0)
        count,cc=cv2.connectedComponents(candidate.byte().cpu().numpy())
        overlap=np.bincount(cc[front.cpu().numpy()],minlength=count).astype(np.float32)
        strength=np.minimum(1,overlap/max(1,area*.02))
        strength[0]=0
        gain=gpu(strength)[gpu(cc)]
        region=F.max_pool2d(gain[None],9,1,4)[0]>0
        points=self.state['points']
        good,idx,dist=project(points[:,:3],q)
        p=points[good]
        kind=(p[:,6]>=8)|((p[:,6]==7)&shaft.flatten()[idx])
        hide=kind&region.flatten()[idx]&(dist<far.flatten()[idx])&~self.protected[good]
        num=int(hide.sum())
        if not num: return normal,normal,0
        x2,z2,_=self.query(dict(self.state,points=p[~hide]),q)
        back=self.compose(self.net,x2,z2,ez,avatar,road)
        blocked=dyn|((torch.where(z.isfinite(),z,0)-z2).abs()<1.e-4)
        a=(fade*gain*~blocked)[...,None]
        out=(normal*(1-a)+back*a).round().byte()
        return normal,out,num
