"""Adaptive resampling where a virtual camera magnifies the LiDAR lattice."""
from shared_stream import SurfaceScene,surface_state,surface_query,measured
from shared_fast import FastScene
from shared_model import torch,cuda,sample,lookup,HALF,F,rays

def patches(state):
    z=state['ranges']
    dirs=state['dirs']
    pos=state['origin']+z[...,None]*dirs
    color,inframe=lookup(state['pano'],dirs,state['focal'])
    label=sample(state['drive'][:1].float(),pos[...,:2]/cuda([HALF,-HALF]),'nearest')[0]
    valid=inframe&(pos[...,2]>.08)&(z>1)
    # Each angular quad must represent a single connected surface.
    quad=lambda a: torch.stack([a[:-1],a.roll(-1,1)[:-1],a[1:],a.roll(-1,1)[1:]],dim=2)
    mask=quad(valid).all(2)
    r=quad(z)
    mask &= r.amax(2)-r.amin(2)<(.025+.022*r.amin(2))
    mask &= ((label[:-1]>=7)|(label[:-1]<2))&(z[:-1]>5.)
    p=quad(torch.cat([pos,color,label[...,None]],-1))[mask]
    return p

def resample(s,q):
    p=s['quads']
    P,f,h,w=q
    local=(p[:,0,:3]-P[:3,3])@P[:3,:3]
    z=local[:,2]
    # Bound the work to magnified cells near the view. A quad facing away
    # from the sensor can still be visible from inside a nearby building.
    visible=(z>.3)&(z<12)&(local[:,0].abs()*f<(w/2+50)*z)&(local[:,1].abs()*f<(h/2+50)*z)
    p=p[visible]
    width=(p[:,1,:3]-p[:,0,:3]).norm(dim=1)
    height=(p[:,2,:3]-p[:,0,:3]).norm(dim=1)
    pixels=torch.maximum(width,height)*f/z[visible]
    blocks=[s['points']]
    for low,high,n in [(4,10,4),(10,22,9),(22,1.e6,14)]:
        a=p[(pixels>low)&(pixels<=high)]
        if not len(a):continue
        line=torch.arange(n,device=z.device)/n
        u,v=torch.meshgrid(line,line,indexing='xy')
        weights=torch.stack([(1-u)*(1-v),u*(1-v),(1-u)*v,u*v],-1).view(-1,4)
        b=weights[1:]@a
        b[:,:,6]=a[:,0:1,6]
        blocks.append(b.reshape(-1,7))
    return torch.cat(blocks)

class DetailScene(FastScene):
    compose=staticmethod(measured)
    @staticmethod
    def query(s,q):
        # Reuse only local, measured near-depth support from the current layer.
        # A background hit in a one-pixel gap must not win over a nearby wall.
        x,z,dyn=surface_query(s,q)
        near=(z<12)&~dyn&x[12].bool()
        count=F.avg_pool2d(near.float()[None],5,1,2)[0]
        fz,idx=F.max_pool2d(torch.where(near,-z,-torch.inf)[None],5,1,2,return_indices=True)
        fix=(count>.20)&(z>-fz[0]+.3)&~dyn
        take=idx[0]
        z=torch.where(fix,-fz[0],z)
        # Copy the matched ray's surface samples, keeping per-ray ground, sky and direction.
        for start,end in [(3,6),(12,14),(16,33)]:
            part=x[start:end]
            part.copy_(torch.where(fix[None],part.flatten(1)[:,take],part))
        return x,z,dyn

    @torch.inference_mode()
    def __init__(self,state,net):
        self.original=dict(surface_state(state),quads=patches(state))
        self.net=net
        from shared_display import object_bounds
        self.bounds=object_bounds(state)

    @torch.inference_mode()
    def render(self,yaw):
        from shared_model import orbit
        from shared_layers import volume_guard
        p=resample(self.original,orbit(yaw))
        self.state=dict(self.original,points=p)
        self.protected=volume_guard(p,self.bounds)
        return super().render(yaw)


