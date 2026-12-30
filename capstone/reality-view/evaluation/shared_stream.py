"""Causal packet reuse and measured-surface display, independent of simulator replay."""
from shared_model import (Backbone,lookup,sample,features,rays,HALF,cuda,torch,F,LAGS)
from shared_fast import FastScene,combine

class StreamEncoder(Backbone):
    def __init__(self):
        super().__init__()
        self.reset()

    def reset(self):
        self.key=None
        self.cache={}
        self.time=-1
        self.misses=self.hits=0

    @torch.inference_mode()
    def encode(self,clip,t,lighting):
        if not max(LAGS)<=t<clip.n: raise IndexError(t)
        key=(clip,lighting)
        if key!=self.key or t<self.time:
            self.reset()
        self.key=key
        self.time=t
        self.cache={k:v for k,v in self.cache.items() if t-max(LAGS)<=k<=t}
        return super().encode(clip,t,lighting)

    def frame(self,clip,t,lighting):
        if self.key!=(clip,lighting) or t>self.time or t<self.time-max(LAGS):
            raise ValueError('Packet outside active window')
        if t not in self.cache:
            self.cache[t]=super().frame(clip,t,lighting)
            self.misses+=1
        else:
            self.hits+=1
        return self.cache[t]

def surface_state(s):
    # Densify only between neighbouring LiDAR samples that share range support.
    # Use current semantic evidence for all extra samples.
    origin=s['origin']
    z=s['ranges']
    tab=s['dirs']
    p=origin+tab*z[...,None]
    rgb,inframe=lookup(s['pano'],tab,s['focal'])
    sem=sample(s['drive'][0:1].float(),p[...,:2]/cuda([HALF,-HALF]),'nearest')[0]
    ok=inframe&(z>1)&(p[...,2]>.11)
    current=torch.cat([p,rgb,sem[...,None]],-1)
    # Include original labels on measured returns even outside the evidence
    # mask used by the drive output. Only the extra interpolants need labels.
    rows=[s['points']]
    for axis in (0,1):
        nextval=current.roll(-1,axis)
        valid=ok&ok.roll(-1,axis)
        if axis==0: valid[-1]=False
        valid &= (z-z.roll(-1,axis)).abs()<(.04+.021*z)
        valid &= (z>5)&(sem>=2)&(sem<=4)&(sem.roll(-1,axis)==sem)
        mid=(current[valid]+nextval[valid])*.5
        mid[:,6]=current[...,6][valid]
        rows.append(mid)
    # The lowest beam can strike a nearby upright surface above its base.
    # Continue only well-supported columns to the road, using bottom colour.
    floor=ok[0]&(z[0]<4.5)&(p[0,:,2]<.95)&((z[0]-z[3]).abs()<.1)
    base=current[0,floor]
    frac=torch.arange(1,10,device=z.device)/10
    foot=base[:,None].expand(-1,len(frac),-1).clone()
    foot[:,:,2]*=frac[None]
    rows.append(foot.flatten(0,1))
    return dict(s,points=torch.cat(rows))

def surface_query(s,q):
    x,z,dyn=features(s,q)
    ray=rays(q)
    observed=q[0][:3,3]-s['origin']+ray*z.clamp_max(150)[...,None]
    cosine=F.cosine_similarity(observed,ray,dim=-1)
    # The back of a structure has no reliable RGB support in a single scan.
    confidence=torch.where((x[19]-.8).abs()<.01,cosine.clamp(0,1),1.)
    return torch.cat([x,confidence[None]]),z,dyn

def measured(net,x,z,ez,avatar,road):
    normal=combine(net,x[:32],z,ez,avatar,road)
    # Constrain correction to valid depth. Blend actual measurements most
    # strongly at projected samples and less on gaps between sparse hits.
    density=F.avg_pool2d(x[12:13],5,1,2)[0]
    core=F.max_pool2d(x[12:13],3,1,1)[0]
    weight=(.55*core+.38*density+.30).clamp_max(.94)*x[32]
    weight=torch.where(z.isfinite()&(z<=ez),weight,0.)[...,None]
    # Average small texture gaps on walls only within the same surface.
    wall=((x[19]-.8).abs()<.01)&z.isfinite()
    packed=torch.cat([x[3:6],z.clamp_max(150)[None],wall[None]])*wall
    smooth=F.avg_pool2d(packed,5,1,2)
    consistent=wall&((smooth[3]/smooth[4].clamp_min(.01)-z).abs()<.2)
    measured=torch.where(consistent[None],smooth[:3]/smooth[4:].clamp_min(.01),x[3:6])
    return torch.lerp(normal.float(),255*measured.permute(1,2,0),weight).round().byte()

class SurfaceScene(FastScene):
    query=staticmethod(surface_query)
    compose=staticmethod(measured)
    @torch.inference_mode()
    def __init__(self,state,net):
        super().__init__(surface_state(state),net)
