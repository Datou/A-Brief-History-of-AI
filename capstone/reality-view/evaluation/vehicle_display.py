"""Shared per-packet vehicle geometry. Layout and destination are display-only inputs."""
import math
import cv2
import numpy as np
import torch
from vehicle3d import Tracker
from vehicle_packets import packet
from geometry640_scene import View
from geometry640_vehicles import Body
from drive_surface import ROOT, DriveView, mesh, HEIGHT
from shared_model import cuda, lookup
from shared_fast import gpu,pavement
from parking_view import polygon
from parking_target import preview
from aisle_policy import scan
from surface_atlas import SurfaceAtlas

def build(track):
    obj=Body()
    obj.build(dict(track,bike=False))
    v=np.asarray(obj.triangles,np.float32)
    colors=np.array(obj.colors,float)
    a,b=track['axis']
    v[:,:,:2]=v[:,:,:2]@np.array([[a,b],[-b,a]])+track['xy']
    z=v[:,:,2].mean(1)/track['size'][2]
    panes=(z>.6)&(colors[:,0,0]<32)&(colors[:,0,2]>31)
    colors[panes]=track['glass']
    n=np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0])
    nz=abs(n[:,2])/np.maximum(1e-6,np.linalg.norm(n,axis=1))
    colors*=.72+.28*nz[:,None,None]
    return v,colors.clip(0,255)

class Ground:
    """Paint and curbs only. No vehicle positions, contours or identities."""
    def __init__(self):
        self.lines={1:[],-1:[]}
        self.curb={1:[],-1:[]}

    def draw(self,s,p,xy,floor):
        if not p.reverse:
            for sign,lines in scan(s):
                self.lines[sign].extend((x+p.x,a,b) for x,a,b in lines if b-a>2.4)
        c,sn=math.cos(p.theta),math.sin(p.theta)
        dx,dy=xy.unbind(-1)
        u,v=dx*c+dy*sn+p.x,-dx*sn+dy*c+p.y
        pts=s['origin']+s['dirs']*s['ranges'][...,None]
        low=(pts[...,2]>.09)&(pts[...,2]<.21)&(s['ranges']<18)
        rgb,ok=lookup(s['pano'],s['dirs'],s['focal'])
        small=torch.cat([pts[low&ok],rgb[low&ok]],1).cpu().numpy()
        small[:,:2]=p.world(small[:,:2])
        for side,lines in self.lines.items():
            if len(lines)<4:continue
            a=np.asarray(lines)
            entry=np.median(a[:,1])
            a=a[abs(a[:,1]-entry)<.24]
            if len(a)<3:continue
            e=np.sort(a[:,0])
            edges=[np.median(g) for g in np.split(e,np.flatnonzero(np.diff(e)>.28)+1) if len(g)>=2]
            if len(edges)<2:continue
            ends=a[:,2][(a[:,2]>entry+5.25)&(a[:,2]<entry+7.1)]
            if not len(ends) and not p.bay:continue
            end=p.bay['end'] if p.bay else np.median(ends)
            d=v*side
            row=(u>=edges[0]-.07)&(u<=edges[-1]+.07)
            dist=torch.stack([(u-x).abs() for x in edges]).amin(0)
            stripe=torch.minimum(torch.where((d>=entry)&(d<=end),dist,1.),torch.where(row,(d-end).abs(),1.))
            floor=torch.lerp(floor,cuda([.91,.91,.92]),((.095-stripe)/.055).clamp(0,1)[...,None])
            near=small[(side*small[:,1]>end+.04)&(side*small[:,1]<end+1.)]
            if len(near):self.curb[side].append(near)
            if not self.curb[side]:continue
            h=np.concatenate(self.curb[side][-36:])
            if len(h)<20:continue
            lo,hi=np.percentile(h[:,1]*side,[4,97])
            bins=np.floor(h[:,0]*3).astype(int)
            j,ind=np.unique(bins,return_inverse=True)
            table=np.zeros((len(j),3),np.float32)
            np.maximum.at(table,ind,h[:,3:])
            key=(u*3).floor()
            shade=cuda(table)[torch.searchsorted(cuda(j),key).clamp_max(len(j)-1)]
            floor=torch.where((row&(d>=lo)&(d<=max(hi,lo+.21)))[...,None],shade,floor)
        return floor

class Scene:
    def __init__(self,environment=False,occlusion_memory=True):
        self.tracker=Tracker(occlusion_memory)
        self.ground=Ground()
        self.atlas=SurfaceAtlas() if environment else None

    @torch.inference_mode()
    def update(self,state,frame):
        r=state['ranges'].cpu().numpy()
        origin=state['origin'].cpu().numpy()
        self.eye=origin
        def clear(xy,h):
            x,y=xy-origin[:2]
            distance=math.hypot(x,y)
            j=round(math.atan2(x,y)*r.shape[1]/(2*math.pi))
            i=round((math.atan2(.53*h-origin[2],distance)*4/math.pi+.5)*(len(r)-1))
            if not 1<=i<len(r)-1:return False
            return (r[i-1:i+2,np.arange(j-3,j+4)%r.shape[1]]>distance+1.).sum()>=15
        if self.tracker.time is not None and not 0<frame['t']-self.tracker.time<=.65:
            self.ground=Ground()
            if self.atlas is not None:self.atlas=SurfaceAtlas()
        self.tracks=self.tracker.step(frame['t'],frame['can']['speed'],frame['can']['yawRate'],packet(state),clear)
        self.bodies=[build(t) for t in self.tracks]

    def draw(self,layers,camera):
        image,solid,z,xy=layers
        if not self.bodies:return layers
        view=View(ROOT,0,camera=camera)
        pitch=float(-camera[0][2,2])
        top=np.clip((pitch-.2)/.67,0,1)
        shadow=np.zeros((360,640),np.uint8)
        trust=[0.]
        for i,((verts,colors),tr) in enumerate(zip(self.bodies,self.tracks),1):
            pos=np.array(tr['xy'])
            a=self.eye[:2]-pos
            b=view.origin[:2]-pos
            cos=a@b/max(.01,np.linalg.norm(a)*np.linalg.norm(b))
            weight=max(top,np.clip((.97-cos)*1.08,0,1))
            if tr['end']:weight*=.5+.5*top
            trust.append(weight)
            view.mesh(verts,colors,i)
            if top>.6:
                pts=verts.reshape(-1,3).copy()
                pts[:,2]=.02
                uv,depth=view.project(pts)
                if depth.min()>.25:cv2.fillConvexPoly(shadow,cv2.convexHull(uv.round().astype('int32')),255)
        owner=gpu(view.owner).long()
        cz=gpu(view.z)
        mask=(owner>0)&(~solid|(z>cz+(.85-1.*top)))
        alpha=gpu(np.array(trust,np.float32))[owner]*mask
        if top<.6:
            alpha*=torch.nn.functional.avg_pool2d((owner>0).float()[None],5,1,2)[0]
        else:
            scale=camera[1][0,0]/camera[0][2,3]
            rad=max(1,round(.12*scale))
            shade=cv2.GaussianBlur(cv2.dilate(shadow,np.ones((2*rad+1,)*2,np.uint8)),(0,0),max(.8,.13*scale))
            pavement_mask=~solid&(owner==0)&(image.amax(2)<119)
            image=(image.float()*(1-.56*gpu(shade).float()*pavement_mask/255)[...,None]).round().byte()
        color=torch.lerp(image.float(),gpu(view.image).float(),alpha[...,None]).round().byte()
        update=mask&(alpha>.35)
        return color,solid|update,torch.where(update,cz,z),xy

    def parking(self,s,net,camera,p,path,phase=None):
        P,K,_=camera
        scene=DriveView(s,net)
        x,z,_=scene.query(scene.state,(cuda(P),float(K[0,0]),360,640))
        near=x[33:35].norm(dim=0)<5.5
        img=scene.compose(net,x,z,None,torch.zeros((*z.shape,3),device=z.device,dtype=torch.uint8),pavement(x,near))
        solid,z,xy=scene.layers[0]
        # Use the measured ground plane only for top views. Accumulate paint
        # even in chase mode so switching the camera does not reset history.
        tex=x[:3].permute(1,2,0)
        visible=(x[14]>.5)&~solid
        base=tex[visible].median(0).values if visible.any() else tex.reshape(-1,3).median(0).values
        support=visible&((tex-base).abs().amax(2)<.055)
        floor=torch.where(support[...,None],.25*tex+.75*base,base)
        if self.atlas is not None:
            self.atlas.update(s,p)
            self.atlas.upper_update(s,p)
            floor=self.atlas.project(p,xy,floor)
        floor=self.ground.draw(s,p,xy,floor)
        if P[2,2]<-.85:
            solid=solid&((x[35]-z)>.24)
            img=torch.where(solid[...,None],img,(floor*255).round().byte())
            if self.atlas is not None:img,solid,z=self.atlas.upper_view(p,camera,img,solid,z)
        elif self.atlas is not None:
            img=torch.where((~solid&near)[...,None],(floor*255).round().byte(),img)
        raw,solid,z,xy=self.draw((img,solid,z,xy),camera)
        overlay=View(ROOT,0,camera=camera)
        car=mesh()
        overlay.mesh(car[:,:,:3],car[:,:,3:],1)
        show=(gpu(overlay.owner)>0)&(~solid|(gpu(overlay.z)<z))
        blue=gpu(polygon(overlay,path,HEIGHT)).float()/255
        shadow=gpu(polygon(overlay,path,.05)).float()/255
        tint=torch.lerp(raw.float()*(1-.12*shadow[...,None]),cuda([12,146,255]),.9*blue[...,None]).round().byte()
        hud=torch.where(show[...,None],gpu(overlay.image),torch.where(solid[...,None],raw,tint))
        if phase is not None and p.bay:
            depth=torch.where(solid,z,torch.inf).cpu().numpy()
            display=preview(hud.cpu().numpy(),camera,p.bay,p.x,p.y,p.theta,phase,depth)
            hud=torch.as_tensor(display,device=raw.device)
        return raw,hud

