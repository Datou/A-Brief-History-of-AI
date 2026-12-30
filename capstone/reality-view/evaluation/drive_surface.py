"""Display-only processing of measured surfaces, action and fixed ego mesh."""
import base64,json,subprocess,math
from functools import lru_cache
import cv2,numpy as np,torch
from shared_model import OUT,HERE,CLS_NAMES,lookup,rays,F,orbit
from shared_fast import gpu
from shared_stream import surface_query,measured
from stream_walls import RoadScene
from geometry640_scene import View

ROOT=OUT/'unified'
HEIGHT=.35

class Driver:
    def __enter__(self):
        self.proc=subprocess.Popen(['node',str(HERE/'drive_intent.mjs')],stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE,text=True,encoding='utf8')
        return self

    def __exit__(self,*args):
        self.proc.stdin.close()
        self.proc.wait(timeout=5)
        self.proc.stdout.close()

    def plan(self,drive,frame,age=0.):
        grid=base64.b64encode(drive.cpu().numpy().tobytes()).decode()
        packet=dict(grid=grid,classes=CLS_NAMES,speed=frame['can']['speed'],time=frame['t'],age=age)
        self.proc.stdin.write(json.dumps(packet)+'\n')
        self.proc.stdin.flush()
        result=json.loads(self.proc.stdout.readline())
        if result['time']!=frame['t']:raise ValueError('Stale action')
        return result

@lru_cache(maxsize=1)
def mesh():
    return np.fromfile(ROOT/'hero.bin',np.float32).reshape(-1,3,6)

@lru_cache(maxsize=24)
def hero(yaw):
    view=View(ROOT,yaw)
    v=mesh()
    view.mesh(v[:,:,:3],v[:,:,3:],1)
    view.z[view.owner==0]=np.inf
    return gpu(view.image),gpu(view.z)

def consistent_history(s):
    # The encoder appends current hits last. Never discard a measured current hit.
    r=s['ranges']
    tab=s['dirs']
    current=(r>1)&(s['origin'][2]+tab[...,2]*r>.16)
    current &= lookup(s['pano'],tab,s['focal'])[1]
    first=len(s['points'])-int(current.sum())
    assert first>=0
    p=s['points'][:first]
    v=p[:,:3]-s['origin']
    xy=v[:,:2].norm(dim=1)
    el=torch.atan2(v[:,2],xy)
    az=torch.atan2(v[:,0],v[:,1])
    i=((el*4/math.pi+.5)*(len(r)-1)).round().long()
    j=(az*r.shape[1]/(2*math.pi)).round().long()%r.shape[1]
    z=r[i.clamp(0,len(r)-1),j]
    swept=(i>=0)&(i<len(r))&(z>v.norm(dim=1)+.18)
    # Very near returns are dense enough for a single sweep. Old returns
    # below the lowest beam cannot be checked against current free space.
    stale=swept|((xy<12)&(p[:,2]<2.65)&(p[:,6]<7))
    return dict(s,points=torch.cat([p[~stale],s['points'][first:]]))

def ground_profile(s):
    # Align ground returns in metres. Median colour along the lane rejects
    # pedestrians, shadows and isolated sky reflections at depth boundaries.
    d=s['dirs']
    r=s['ranges']
    p=s['origin']+d*r[...,None]
    col,valid=lookup(s['pano'],d,s['focal'])
    good=valid&(p[...,2].abs()<.11)&(r>1)&(p[...,0].abs()<5)&(p[...,1].abs()<10)
    xy=p[good][:,:2].cpu().numpy()
    c=col[good].cpu().numpy()
    if len(c)<20:return None
    bins=np.floor(xy[:,0]*10+50).astype(int).clip(0,99)
    ids=np.argsort(bins)
    part=np.split(c[ids],np.cumsum(np.bincount(bins,minlength=100))[:-1])
    ok=[i for i,v in enumerate(part) if len(v)>=5]
    if not ok:return None
    colors=np.array([np.median(part[i],0) for i in ok])
    table=np.stack([np.interp(np.arange(100),ok,v) for v in colors.T],1)
    return gpu(table.astype(np.float32))

def ribbon(trajectory,xy):
    # Sample lateral distance to the time-parametrised controller path.
    t=np.asarray(trajectory,np.float32)
    t=t[np.r_[True,np.diff(t[:,1])>1e-5]]
    if len(t)<2 or t[-1,1]<=2.35:return torch.zeros_like(xy[...,0])
    y=xy[...,1].contiguous()
    path=gpu(t)
    k=torch.searchsorted(path[:,1].contiguous(),y).clamp(1,len(t)-1)
    a,b=path[k-1],path[k]
    u=((y-a[...,1])/(b[...,1]-a[...,1]).clamp_min(1e-5)).clamp(0,1)
    offset=(xy[...,0]-torch.lerp(a[...,0],b[...,0],u)).abs()
    return ((.62-offset)/.08).clamp(0,1)*((t[-1,1]-y)/.22).clamp(0,1)*(y>2.28)

class DriveView(RoadScene):
    @torch.inference_mode()
    def __init__(self,state,net,plan=None):
        super().__init__(consistent_history(state),net)
        self.profile=ground_profile(state)
        self.plan=plan
        self.layers=[]

    @staticmethod
    def query(s,q):
        x,z,dyn=surface_query(s,q)
        ray=rays(q)
        eye=q[0][:3,3]
        dist=(eye[2]-.05)/(-ray[...,2]).clamp_min(.001)
        xy=eye[:2]+dist[...,None]*ray[...,:2]
        return torch.cat([x,xy.permute(2,0,1),dist[None]]),z,dyn

    def compose(self,net,x,z,ez,avatar,road):
        # Use actual ego geometry only after all scene processing.
        inf=torch.full_like(z,torch.inf)
        color=measured(net,x,z,inf,avatar,road)
        xy=x[33:35].permute(1,2,0)
        dist=x[35]
        near=xy.norm(dim=-1)<5.5
        solid=z.isfinite()&(z<dist+.12)
        # Sparse splats initially use a 7x7 footprint. Trim the unsupported
        # outer rim at close range, retaining real hits and adjacent samples.
        support=F.max_pool2d(x[12:13],3,1,1)[0]>.5
        rim=solid&~support&(x[18]<.5)&(x[17]<.36)&(x[19]<.7)&(dist<38)
        solid &= ~rim
        asphalt=x[:3].permute(1,2,0)
        if self.profile is not None:
            lateral=self.profile[(xy[...,0]*10+50).long().clamp(0,99)]
            asphalt=torch.where(((x[14]<.5)&near)[...,None],lateral,asphalt)
        ground=(255*asphalt).round().clamp(0,255).byte()
        color=torch.where(((near|rim)&~solid)[...,None],ground,color)
        # A sparse silhouette picks up background colour at RGB/LiDAR boundaries.
        # Use measured neighbours on the same depth layer, never the road behind it.
        actor=(x[18]>.5)&solid
        evidence=x[12]*actor
        packed=torch.cat([x[3:6],z.clamp_max(150)[None],evidence[None]])*evidence
        mean=F.avg_pool2d(packed,5,1,2)
        ref=mean[:4]/mean[4:].clamp_min(.01)
        close=actor&((ref[3]-z).abs()<.32)&(mean[4]>.10)
        blend=torch.where(support,.53,.84)*close*(x[19]>.35)
        # Keep details on measured metal and glass. Soften unsupported contours
        # and close only narrow gaps bounded on both sides by one depth layer.
        outer=actor&~support
        rgb=color.permute(2,0,1).float()
        avg=F.avg_pool2d(rgb,3,1,1)
        rgb=torch.where(outer[None],avg,rgb)
        vehicle=actor&(x[19]<.25)
        for dim in (0,1):
            left,right=vehicle.roll(-1,dim),vehicle.roll(1,dim)
            edge=(z.roll(-1,dim)-z.roll(1,dim)).abs()<.28
            fill=left&right&edge&~solid
            fill.select(dim,0).zero_()
            fill.select(dim,-1).zero_()
            rgb=torch.where(fill[None],(rgb.roll(-1,dim+1)+rgb.roll(1,dim+1))*.5,rgb)
            z=torch.where(fill,(z.roll(-1,dim)+z.roll(1,dim))*.5,z)
            solid |= fill
        color=torch.lerp(rgb,255*ref[:3],blend[None]).permute(1,2,0).round().byte()
        self.layers.append((solid,z,xy))
        return color

    @torch.inference_mode()
    def reconstruct(self,yaw,mode='road',cut=True):
        self.layers.clear()
        before,after,_=super().render(yaw,mode if cut else 'local')
        cover,depth,xy=self.layers[-1 if cut else 0]
        if cut and len(self.layers)>1:
            front,z0,_=self.layers[0]
            keep=front&(before==after).all(-1)
            depth=torch.where(keep,z0,depth)
            cover=cover|keep
        return (after if cut else before),cover,depth,xy

    @torch.inference_mode()
    def render(self,yaw,mode='road',intent=True,cut=True,height=HEIGHT):
        layers=self.reconstruct(yaw,mode,cut)
        return overlay(yaw,layers,self.plan if intent else None,height)

@torch.inference_mode()
def overlay(yaw,layers,plan=None,height=HEIGHT):
    image,cover,depth,xy=layers
    avatar,ez=hero(yaw)
    show=ez.isfinite()&(~cover|(ez<depth))
    alpha=torch.zeros_like(depth)
    hud=image
    if plan:
        eye=orbit(yaw)[0][:3,3]
        plane=xy+(eye[:2]-xy)*(height/(eye[2]-.05))
        trajectory=plan['action']['trajectory']
        clear=~cover&~show
        alpha=ribbon(trajectory,plane)*clear
        shadow=ribbon(trajectory,xy)*clear
        tint=image.new_tensor([8,144,255]).float()
        under=image.float()*(1-.14*shadow[...,None])
        hud=torch.lerp(under,tint,(.9*alpha)[...,None]).round().byte()
    return torch.where(show[...,None],avatar,hud),torch.where(show[...,None],avatar,image),alpha


