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
        length=np.clip(2.42*width,3.65,5.3) if end else np.clip(max(l+.17,2.18*width),3.25,6.25)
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
        yield dict(T=T,size=[float(length),float(width),h],color=paint,cabin=[start,stop],bike=False),p

class VehicleLayer:
    def __init__(self,s):
        self.bodies=[]
        self.summary=[]
        for body,p in vehicles(s):
            obj=Body()
            obj.build(body)
            T=body['T']
            xyz=np.asarray(obj.triangles,np.float32)@T[:3,:3].T+T[:3,3]
            self.bodies.append((xyz,np.clip(np.array(obj.colors),0,255),p))
            self.summary.append(dict(xy=T[:2,3].tolist(),size=body['size'],points=len(p),rgb=body['color'].tolist()))

    def draw(self,layers,yaw):
        if not self.bodies:return layers
        image,cover,depth,xy=layers
        view=View(ROOT,yaw)
        for xyz,color,p in self.bodies:view.mesh(xyz,color,2)
        mesh=gpu(view.owner)>0
        z=gpu(view.z)
        # Strongly prefer measured surfaces. Only fill missing faces, or
        # points on the far side of a projected body. Respect nearer traffic.
        fill=mesh&(~cover|(depth>z+.32))
        out=torch.where(fill[...,None],gpu(view.image),image)
        return out,cover|fill,torch.where(fill,z,depth),xy

