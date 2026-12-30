"""Metric, camera-independent vehicle surface completion from the current fused packet."""
import numpy as np
import cv2,torch
from geometry640_scene import View
from geometry640_vehicles import Body,paint_color
from shared_model import lookup,G,N
from shared_fast import gpu
from drive_surface import ROOT

def vehicles(state):
    d=state['dirs']
    z=state['ranges']
    pts=state['origin']+d*z[...,None]
    rgb,ok=lookup(state['pano'],d,state['focal'])
    valid=ok&(z>1)&(pts[...,2]>.16)&(pts[...,2]<3)&(pts[...,:2].abs().amax(-1)<N*G/2)
    data=torch.cat((pts[valid],rgb[valid]*255),1).cpu().numpy()
    u,v=(data[:,:2]*[1/G,-1/G]+N/2).astype(int).T
    sem=state['drive'][0].cpu().numpy()
    actor=sem[v,u]==2
    grid=np.zeros_like(sem)
    grid[v[actor],u[actor]]=1
    n,cc,stats,_=cv2.connectedComponentsWithStats(cv2.dilate(grid,np.ones((3,3),np.uint8)))
    ids=cc[v,u]
    for k in range(1,n):
        sel=(ids==k)&actor
        if sel.sum()<35:continue
        p=data[sel]
        h=float(np.percentile(p[:,2],99.5))
        if not 1.04<h<2.45:continue
        # A single visible end does not determine the length. Infer the axis
        # normal to it, and anchor the imputed far end away from the sensor.
        box=cv2.boxPoints(cv2.minAreaRect(p[:,:2].copy()))
        edges=np.diff(box,axis=0)[:2]
        span=np.linalg.norm(edges,axis=1)
        end=span.max()<2.55
        if end and (span.min()>1.38 or span.max()<1.3):continue
        fwd=edges[span.argmin() if end else span.argmax()]
        if end:
            # Fit at bumper height, reducing the effect of roof overhangs.
            strip=p[(p[:,2]>.2*h)&(p[:,2]<.55*h),:2]
            if len(strip)>12:
                e,Q=np.linalg.eigh(np.cov(strip.T))
                if e[0]<.18*e[1]:fwd=Q[:,0].astype(np.float32)
        fwd=fwd/max(np.linalg.norm(fwd),.0001)
        if np.linalg.norm(fwd)<.95:continue
        # Default to the more visible end being the rear. Upper-body
        # asymmetry can reverse this estimate when the roof is visible.
        if fwd@p[:,:2].mean(0)<0:fwd=-fwd
        basis=np.stack([fwd,[-fwd[1],fwd[0]]],1)
        xy=p[:,:2]@basis
        lo,hi=np.percentile(xy,[.4,99.6],axis=0)
        l,w=hi-lo
        if not end and (l>6.15 or w>2.43):continue
        if w>2.4:continue
        width=np.clip(max(w,.98*h),1.64,2.21)
        length=np.clip(2.3*width,3.65,5.3) if end else np.clip(l+.10,3.25,6.25)
        center=(lo+hi)*.5
        if end or (length>l+.35 and lo[0]>2):center[0]=lo[0]+length/2
        if not end and w<width-.16:center[1]=np.sign(center[1])*(np.min(abs(xy[:,1]))+width/2)
        mid=p[(p[:,2]>.28*h)&(p[:,2]<.71*h)]
        paint=paint_color([mid[:,3:] if len(mid)>10 else p[:,3:]])
        roof=(xy[p[:,2]>.80*h,0]-center[0])/length
        start,stop=-.35,.23
        if len(roof)>=12 and np.ptp(roof)>.24:
            a,b=np.percentile(roof,[2,98])
            if a+b>0:
                basis*=-1
                center*=-1
                a,b=-b,-a
            start,stop=np.clip(a,-.475,-.18),np.clip(b,.11,.36)
        T=np.eye(4,dtype=np.float32)
        T[:2,:2]=basis
        T[:2,3]=basis@center
        yield dict(T=T,size=[float(length),float(width),h],color=paint,cabin=[start,stop],bike=False,end=end),p

def texture(body,p,xyz,colors):
    # Transfer measured colour statistics by relative elevation. In particular
    # a bright sky reflection and a dark window need different estimates.
    h=body['size'][2]
    level=p[:,2]/h
    def band(lo,hi,q,default):
        c=p[(level>lo)&(level<hi),3:6]
        return np.percentile(c,q,axis=0) if len(c)>6 else np.asarray(default)
    glass=band(.72,.90,55,[60,65,72])
    # Isolate neutral window returns from the coloured A-pillar and roof.
    tint=p[:,3:]
    neutral=tint[(level>.68)&(level<.91)&(np.ptp(tint,axis=1)<40)]
    if len(neutral)>max(6,len(p)*.012):glass=np.median(neutral,axis=0)
    upper=band(.85,1.,68,body['color'])
    lower=band(.18,.39,45,[54,56,65])
    paint=band(.44,.63,55,body['color'])
    z=xyz[:,:,2].mean(1)/h
    out=colors.copy()
    pane=(colors[:,0,0]<32)&(colors[:,0,2]>31)&(z>.6)
    out[pane]=glass
    roof=z>.95
    out[roof]=.5*upper+.5*np.asarray(body['color'])*1.24
    side=(z>.3)&(z<.64)&~pane
    out[side]=.65*out[side]+.35*paint
    base=(z<=.3)
    out[base]=.6*out[base]+.4*lower
    return np.clip(out,0,255)

class VehicleLayer:
    def __init__(self,s):
        self.bodies=[]
        self.summary=[]
        for body,p in vehicles(s):
            obj=Body()
            obj.build(body)
            T=body['T']
            xyz=np.asarray(obj.triangles,np.float32)@T[:3,:3].T+T[:3,3]
            self.bodies.append((xyz,texture(body,p,xyz,np.array(obj.colors,float)),body['end']))
            self.summary.append(dict(xy=T[:2,3].tolist(),size=body['size'],points=len(p),rgb=body['color'].tolist()))

    def draw(self,layers,yaw):
        if not self.bodies:return layers
        image,cover,depth,xy=layers
        view=View(ROOT,yaw)
        for xyz,color,end in self.bodies:view.mesh(xyz,color,1 if end else 2)
        mesh=gpu(view.owner)>0
        z=gpu(view.z)
        # Strongly prefer measured surfaces. Only fill missing faces, or
        # points on the far side of a projected body. Respect nearer traffic.
        fill=mesh&(~cover|(depth>z+.32))
        alpha=torch.where(gpu(view.owner)==1,.45,.9)
        # Fade unreliable edges of an extrapolated mesh.
        support=torch.nn.functional.avg_pool2d(mesh.float()[None],9,1,4)[0]
        weight=alpha*support.square()*fill
        out=torch.lerp(image.float(),gpu(view.image).float(),weight[...,None]).round().byte()
        return out,cover|fill,torch.where(fill,z,depth),xy

