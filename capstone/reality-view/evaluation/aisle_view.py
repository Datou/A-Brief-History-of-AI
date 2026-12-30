"""Keep the aisle centred during search and zoom to the selected space on reverse."""
import math
import numpy as np
from geometry640_sensors import orbit_camera

def auto_camera(policy,t):
    u=np.clip((t-4)/8,0.,1.)
    k=float(u*u*(3-2*u))
    left=9.
    if policy.reverse:
        left=max(0.,(policy.bay['entry']+policy.bay['end'])/2-policy.sign*policy.y)
    P,K,spec=orbit_camera(0.,back_m=17.74*(1-k),up_m=5.53+(13.5+min(12,left*1.5)-5.53)*k,
                          pitch_deg=10+80*k)
    if policy.reverse:
        weight=min(1.,policy.dist/3.)
        P[1,3]-=weight*min(left*.5,3.8)
    return P,K,spec


from types import SimpleNamespace
import torch
from parking_memory import ParkedSurfaces
from parking_view import polygon,parking_view as chase
from aisle_policy import scan
from geometry640_scene import View
from shared_model import cuda, lookup
from shared_fast import gpu,pavement
from drive_surface import DriveView,mesh,ROOT,HEIGHT

class Rows:
    """Track measured line positions and parked bodies on BOTH sides of the aisle."""
    def __init__(self):
        self.lines={1:[],-1:[]}
        self.curb={1:[],-1:[]}
        self.models={k:ParkedSurfaces() for k in self.lines}
        self.start={}
        self.rows={}

    def update(self,s,p):
        if not p.reverse:
            for sign,lines in scan(s):
                for x,a,b in lines:
                    if b-a>2.4:self.lines[sign].append((x+p.x,a,b))
        dirs=s['dirs']
        cloud=s['origin']+dirs*s['ranges'][...,None]
        low=(cloud[...,2]>.09)&(cloud[...,2]<.205)&(s['ranges']<18)
        rgb,ok=lookup(s['pano'],dirs,s['focal'])
        small=torch.cat([cloud[low&ok],rgb[low&ok]],1).cpu().numpy()
        small[:,:2]=p.world(small[:,:2])
        bodies=[]
        for side,tracks in self.lines.items():
            if len(tracks)<2:continue
            a=np.array(tracks)
            entry=np.median(a[:,1])
            a=a[abs(a[:,1]-entry)<.3]
            if len(a)<2:continue
            edges=np.sort(a[:,0])
            groups=np.split(edges,np.flatnonzero(np.diff(edges)>.3)+1)
            lines=np.array([np.median(g) for g in groups if len(g)>=min(2,len(tracks)//2)])
            spacing=np.diff(lines)
            spacing=spacing[(spacing>2.65)&(spacing<3.8)]
            if not len(spacing):continue
            width=np.median(spacing)
            end=a[:,2]-entry
            valid=end[(end>5.2)&(end<7.1)]
            if not len(valid) and not p.bay:continue
            depth=p.bay['end']-p.bay['entry'] if p.bay else np.median(valid)
            end=entry+depth
            # Index zero is reserved in ParkedSurfaces. Put the origin outside
            # the search envelope, so that no actual bay is skipped.
            anchor=self.start.setdefault(side,lines[0])
            model=dict(x=anchor-9.5*width,width=width,entry=entry,end=end)
            proxy=SimpleNamespace(x=p.x,y=p.y,theta=p.theta,sign=side,world=p.world,bay=model)
            inferred=[]
            for vertices,colors in self.models[side].update(s,proxy):
                # A side panel in shade is a poor estimate of the roof.
                # Recover illuminated paint from high, chromatic samples.
                center=p.world(vertices[:,:,:2].reshape(-1,2).mean(0))[0]
                k=round((center-model['x'])/width)
                if k in self.models[side].memory:
                    # Extend only to adjacent, observed parked vehicles. Do not
                    # infer unoccupied stalls beyond the last measured stripe.
                    if len(self.models[side].memory[k])>=3:
                        edge=anchor+(k-10)*width
                        inferred.extend([edge,edge+width])
                    pts=np.concatenate(self.models[side].memory[k])
                    h=vertices[...,2].max()
                    upper=pts[(pts[:,2]>.4*h)&(pts[:,2]<h),3:]
                    tint=upper[np.ptp(upper,axis=1)>45]
                    if len(tint)>30:
                        paint=np.percentile(tint,90,axis=0)
                        pane=vertices[:,:,2].mean(1)/h
                        enamel=(np.ptp(colors[:,0],axis=1)>32)&(pane>.32)
                        colors[enamel]=.28*colors[enamel]+.72*paint
                bodies.append((vertices,colors))
            if inferred:
                extra=[e for e in inferred if np.min(abs(lines-e))>.28]
                lines=np.sort(np.unique(np.r_[lines,extra]))
            y=side*small[:,1]
            near=small[(y>end+.1)&(y<end+.95)]
            if len(near):self.curb[side].append(near)
            lip=None
            if self.curb[side]:
                h=np.concatenate(self.curb[side][-45:])
                if len(h)>18:
                    lip=np.percentile(side*h[:,1],[4,98])
                    # Aggregate only observed curb colour in longitudinal bins.
                    bins=np.floor(h[:,0]*4).astype(int)
                    table=np.zeros((200,3),np.float32)
                    base=np.percentile(h[:,3:],85,axis=0)
                    table[:]=base
                    for j in np.unique(bins):
                        if -80<=j<120:table[j+80]=np.percentile(h[bins==j,3:],85,axis=0)
                    lip=(*lip,cuda(table))
            self.rows[side]=(lines,entry,end,lip)
        return bodies

@torch.inference_mode()
def parking_view(s,net,camera,p,path):
    if not hasattr(p,'rows'):p.rows=Rows()
    bodies=p.rows.update(s,p)
    P,K,_=camera
    if P[2,2]>=-.92:return chase(s,net,camera,p,path)
    q=(cuda(P),float(K[0,0]),360,640)
    scene=DriveView(s,net)
    x,z,_=scene.query(scene.state,q)
    xy=x[33:35].permute(1,2,0)
    img=scene.compose(net,x,z,None,torch.zeros((*z.shape,3),device=z.device,dtype=torch.uint8),pavement(x,xy.norm(dim=-1)<5.5))
    solid,z,xy=scene.layers[0]
    view=View(ROOT,0,camera=camera)
    for vertices,colors in bodies:view.mesh(vertices,colors,2)
    cz=gpu(view.z)
    body=gpu(view.owner)==2
    if P[2,2]<-.92:
        # Use ground colour only with local support. Avoid backprojecting
        # vehicle and curb textures onto the ground behind their silhouettes.
        dx,dy=xy.unbind(-1)
        c,sn=math.cos(p.theta),math.sin(p.theta)
        u=dx*c+dy*sn+p.x
        v=-dx*sn+dy*c+p.y
        tex=x[:3].permute(1,2,0)
        visible=(x[14]>.5)&~solid
        base=tex[visible].median(0).values if visible.any() else tex.reshape(-1,3).median(0).values
        supported=visible&((tex-base).abs().amax(2)<.055)
        floor=torch.where(supported[...,None],.25*tex+.75*base,base)
        paint=visible&(tex.amin(2)>.65)&((tex.amax(2)-tex.amin(2))<.14)
        paint&=torch.nn.functional.avg_pool2d(paint.float()[None],3,1,1)[0]>.35
        floor=torch.where(paint[...,None],tex,floor)
        for sign,(lines,entry,end,lip) in p.rows.rows.items():
            d=sign*v
            dist=torch.stack([(u-float(l)).abs() for l in lines]).amin(0)
            side=(d>=entry)&(d<=end)
            row=(u>lines[0]-.07)&(u<lines[-1]+.07)
            white=((.095-torch.minimum(torch.where(side,dist,1.),torch.where(row,(d-end).abs(),1.)))/.055).clamp(0,1)
            floor=torch.where((row&paint&(d>=entry-.1))[...,None],base,floor)
            floor=torch.lerp(floor,cuda([.91,.91,.92]),white[...,None])
            if lip is not None:
                low,high,palette=lip
                band=(d>=low)&(d<=max(high,low+.18))&row
                floor=torch.where(band[...,None],palette[(u*4+80).long().clamp(0,199)],floor)
        # Only discard low road splats. A foreground return in front of
        # any fitted vehicle remains visible.
        solid=solid&((x[35]-z)>.24)
        img=torch.where(solid[...,None],img,(floor*255).round().clamp(0,255).byte())
    fill=body&(~solid|(cz<z+.11))
    img=torch.where(fill[...,None],gpu(view.image),img)
    solid=solid|fill
    z=torch.where(fill,cz,z)
    overlay=View(ROOT,0,camera=camera)
    car=mesh()
    overlay.mesh(car[:,:,:3],car[:,:,3:],1)
    show=(gpu(overlay.owner)>0)&(~solid|(gpu(overlay.z)<z))
    blue=gpu(polygon(overlay,path,HEIGHT)).float()/255
    shadow=gpu(polygon(overlay,path,.05)).float()/255
    tint=torch.lerp(img.float()*(1-.12*shadow[...,None]),cuda([12,146,255]),.9*blue[...,None]).round().byte()
    hud=torch.where(show[...,None],gpu(overlay.image),torch.where(solid[...,None],img,tint))
    return img,hud

