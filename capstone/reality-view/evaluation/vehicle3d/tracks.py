"""One causal tracker. Coordinates are metres, x right, y forward, yaw positive left."""
from collections import deque
import math
import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment

def basis(a):
    c,s=math.cos(a),math.sin(a)
    return np.array([[c,-s],[s,c]])

def wrap(a):
    return (a+np.pi/2)%np.pi-np.pi/2

def bounds(p):
    return np.percentile(p,[.5,99.5],axis=0)

# Fit two perpendicular visible faces, avoiding a diagonal through an L-shaped scan.
angles=np.deg2rad(np.arange(0,90,2))
normals=np.stack([np.cos(angles),np.sin(angles)],0)

def fit(points,eye):
    h=np.percentile(points[:,2],99.7)
    if not 1.04<h<2.58:return
    band=points[(points[:,2]>.27)&(points[:,2]<.58*h),:2]
    if len(band)<12:band=points[:,:2]
    band=band[::max(1,len(band)//180)]
    q=band-eye
    u=q@normals
    v=q@np.stack([-normals[1],normals[0]])
    def nearest(x):
        x=x*np.sign(x.mean(0))
        return abs(x-np.percentile(x,3,axis=0))
    score=np.minimum(nearest(u),nearest(v)).clip(max=.22).mean(0)
    angle=angles[score.argmin()]
    a,b=bounds(points[:,:2]@basis(angle))
    span=b-a
    end=span.max()<2.62
    if (span[0]<span[1])!=end:angle+=math.pi/2
    R=basis(angle)
    lo,hi=bounds((points[:,:2]-eye)@R)
    l,w=hi-lo
    if not .84<w<2.65 or l>6.25:return
    if end and (l>1.65 or w<1.17):return
    width=np.clip(w if w>1.42 else h*1.1,1.55,2.2)
    length=np.clip(width*2.13,3.45,5.25) if end else np.clip(l+.08,3.22,5.8)
    size=np.array([length,width,h])
    mid=(lo+hi)*.5
    center=eye+R@(mid+np.sign(mid)*np.maximum(0,(size[:2]-(hi-lo))*.5))
    return center,angle,size,end

def detections(points,eye):
    if not len(points):return []
    # Components on a 12.5 cm BEV grid; no lane or parking-space coordinates.
    grid=np.zeros((512,512),np.uint8)
    i,j=np.floor(points[:,:2]*8+256).astype(int).T
    grid[i,j]=1
    n,labels=cv2.connectedComponents(cv2.dilate(grid,np.ones((4,4),np.uint8)))
    ids=labels[i,j]
    result=[]
    for k in np.flatnonzero(np.bincount(ids)>=26):
        p=points[ids==k]
        known=p[:,6]>=0
        if known.any() and (p[:,6]==2).mean()<.065:continue
        if np.ptp(p[:,:2],0).max()>6.7:continue
        obs=fit(p,eye)
        if obs is None:continue
        center,angle,size,end=obs
        # Bound history cost without selecting a particular beam or scan line.
        sel=np.linspace(0,len(p)-1,min(len(p),300),dtype=int)
        result.append((center,angle,size,end,p[sel,:6].copy()))
    return result

def appearance(p,h):
    valid=p[(p[:,3]>=0)&(p[:,2]>.27*h)]
    if len(valid)<10:return [110,116,124],[90,100,108]
    colors=valid[:,3:]
    bright=colors.max(1)
    chroma=np.ptp(colors,axis=1)
    use=(chroma>35)&(bright>70)&(chroma>.28*bright)
    if use.sum()>=max(10,.07*len(colors)):
        c=colors[use]
        # Chromaticity suppresses variations due to illumination.
        unit=c/c.sum(1,keepdims=True)
        centre=np.median(unit,axis=0)
        c=c[np.linalg.norm(unit-centre,axis=1)<.16]
        paint=np.percentile(c,83,axis=0) if len(c)>5 else np.median(colors[use],0)
    else:paint=np.percentile(colors,66,axis=0)
    glass=colors[(valid[:,2]>.67*h)&(valid[:,2]<.93*h)&(chroma<38)]
    return paint.clip(18,246).tolist(),(np.median(glass,0).tolist() if len(glass)>10 else [81,90,105])

class Track:
    def __init__(self,key,d):
        self.id=key
        self.center,self.angle,self.size,self.end,_=d
        self.history=deque(maxlen=28)
        self.velocity=np.zeros(2)
        self.misses=self.hits=0
        self.age=0.
        self.reacquire=0
        self.fit(d,0.)

    def fit(self,d,dt):
        center,angle,size,end,p=d
        elapsed=dt+self.age
        if self.hits:
            delta=wrap(angle-self.angle)
            if abs(delta)>1.0 and not end and self.end:
                self.angle=angle
                self.history.clear()
                self.reacquire=0
                self.velocity[:]=0
                self.center=center
                self.size=size
                delta=0
            if abs(delta)>1.0:
                # Side and end are ambiguous for heavily occluded fragments.
                delta=wrap(delta+np.pi/2)
            self.angle+=np.clip(delta,-.24,.24)*(.23 if end else .48)
            R=basis(self.angle)
            prior=self.center+self.velocity*elapsed
            lo,hi=bounds((p[:,:2]-prior)@R)
            half=self.size[:2]/2
            # Register using observed faces. Unseen sides contribute no motion.
            err=np.stack((lo+half,hi-half))
            best=err[np.argmin(abs(err),axis=0),np.arange(2)]
            full=(hi-lo)>.76*self.size[:2]
            correction=np.where(full,(hi+lo)/2,best)
            if self.hits>4 and not self.end:
                # Partially seen faces constrain only the normal component.
                inside=(lo>-half-.12)&(hi<half+.12)
                correction[inside&~full]=0.
            if np.linalg.norm(center-prior)>.45 and abs(delta)<.24:
                correction=.8*correction+.2*((center-prior)@R)
            diff=R@correction
            # A glimpse of the nose behind an occluder can fit a short box
            # displaced by metres. Require consistent motion before releasing
            # an established stationary track after an interruption.
            if self.reacquire and np.linalg.norm(diff)>.20:
                self.reacquire-=1
                if self.reacquire:
                    self.age=0.
                    self.misses=0
                    return
            self.reacquire=0
            self.center=prior+diff*.82
            self.velocity+=.41*diff/max(.05,elapsed)
            if np.linalg.norm(self.velocity)<.37:self.velocity[:]=0.
            if np.linalg.norm(self.velocity)>22:self.velocity*=22/np.linalg.norm(self.velocity)
            # A sudden motion change invalidates stale aligned surfaces.
            if np.linalg.norm(diff)>1.1:self.history.clear()
            if (not end and abs(wrap(angle-self.angle))<.5) or self.end:
                self.size=.72*self.size+.28*size
            self.end=self.end and end
        self.hits+=1
        self.age=self.misses=0
        p[:,:2]=(p[:,:2]-self.center)@basis(self.angle)
        self.history.append(p)

    def model(self,ego,heading):
        p=np.concatenate(self.history)
        lo,hi=bounds(p[:,:2])
        span=hi-lo
        size=self.size.copy()
        if not self.end:
            size[:2]=np.clip(.6*size[:2]+.4*span,[3.18,1.5],[5.85,2.22])
        size[2]=np.clip(np.percentile(p[:,2],99.6),1.05,2.55)
        center=self.center+self.age*self.velocity
        paint,glass=appearance(p,size[2])
        top=p[p[:,2]>.81*size[2],0]/size[0]
        moving=np.linalg.norm(self.velocity)>1.
        axis=basis(self.angle)[:,0]
        if not hasattr(self,'flip') or moving or (len(top)>8 and abs(np.mean(top))>.09):
            self.flip=(self.velocity@axis<0) if moving else (len(top)>8 and np.mean(top)>.035)
        flip=self.flip
        if flip:top=-top
        cabin=[-.34,.21]
        if len(top)>15 and np.ptp(top)>.21:
            cabin=np.clip(np.percentile(top,[3,97]),[-.47,.12],[-.19,.35]).tolist()
        return dict(id=self.id,xy=((center-ego)@heading).tolist(),
                    axis=((axis*(-1 if flip else 1))@heading).tolist(),size=size.tolist(),
                    velocity=(self.velocity@heading).tolist(),color=paint,glass=glass,cabin=cabin,
                    hits=self.hits,misses=self.misses,history=len(self.history),end=bool(self.end))

class Tracker:
    def __init__(self,occlusion_memory=True):
        self.occlusion_memory=occlusion_memory
        self.reset()

    def reset(self):
        self.ego=np.zeros(2)
        self.yaw=self.speed=0.
        self.time=None
        self.tracks=[]
        self.counter=0

    def step(self,t,speed,yaw_rate,points,clear=None):
        """One update per packet. Nx7 [x,y,z,r,g,b,semantic], -1 for unknown."""
        points=np.asarray(points,dtype=float)
        if points.ndim!=2 or points.shape[1]!=7:raise ValueError('Expected Nx7 packet')
        if not np.isfinite([t,speed,yaw_rate]).all():raise ValueError('Invalid CAN packet')
        if self.time is not None and (t<=self.time or t-self.time>.65):self.reset()
        dt=t-self.time if self.time is not None else 0.
        turn=dt*yaw_rate
        dist=dt*(.5*self.speed+.5*speed)
        self.ego+=dist*basis(self.yaw+turn*.5)[:,1]
        self.yaw+=turn
        self.time,self.speed=t,speed
        R=basis(self.yaw)
        ok=np.isfinite(points).all(1)&(np.abs(points[:,:2]).max(1)<32)&(points[:,2]>.23)&(points[:,2]<3.5)
        found=detections(points[ok],np.zeros(2))
        obs=[]
        for center,a,size,end,p in found:
            p[:,:2]=p[:,:2]@R.T+self.ego
            obs.append((self.ego+R@center,a+self.yaw,size,end,p))
        cost=np.full((len(self.tracks),len(obs)),1e6)
        for i,tr in enumerate(self.tracks):
            pred=tr.center+(tr.age+dt)*tr.velocity
            for j,(pos,a,size,end,_) in enumerate(obs):
                gap=np.linalg.norm(pos-pred)
                if gap>min(4.5,1.3+(dt+tr.age)*(10 if tr.hits<3 else 4)):continue
                cost[i,j]=gap+.38*abs(wrap(a-tr.angle))+.5*abs(size[2]-tr.size[2])
        match={i:j for i,j in zip(*linear_sum_assignment(cost)) if cost[i,j]<1e5}
        keep=[]
        for i,tr in enumerate(self.tracks):
            if i in match:tr.fit(obs[match[i]],dt)
            else:
                tr.misses+=1
                tr.age+=dt
                xy=(tr.center+tr.age*tr.velocity-self.ego)@R
                stationary=self.occlusion_memory and tr.hits>=10 and np.linalg.norm(tr.velocity)<.12 and clear is not None
                if stationary and tr.misses>=2:tr.reacquire=3
                ttl=5. if stationary and np.linalg.norm(xy)<18. else 1.05
                if tr.hits<2 or tr.age>ttl:continue
                if clear is not None and clear(xy,tr.size[2]):continue
            keep.append(tr)
        for j,d in enumerate(obs):
            if j not in match.values():
                self.counter+=1
                keep.append(Track(self.counter,d))
        self.tracks=keep
        return [tr.model(self.ego,R) for tr in keep if tr.hits>=2 and (not tr.misses or tr.hits>=4)]

