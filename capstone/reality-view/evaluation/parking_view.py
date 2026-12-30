"""Automatic overhead RV. Draw the path and SUV only on a copy of the finished RV."""
import math
import numpy as np
import torch,cv2
from geometry640_scene import View
from geometry640_sensors import orbit_camera
from shared_model import cuda
from shared_fast import gpu,pavement
from drive_surface import DriveView,mesh,ROOT,HEIGHT
from loop_visibility import VisibleLayer
from parking_memory import ParkedSurfaces

def auto_camera(policy,t):
    # Approach from chase, ease into a vehicle-up vertical perspective.
    u=np.clip((t-4)/8,0.,1.)
    k=float(u*u*(3-2*u))
    # A rejected request still needs a view of the obstructed approach.
    remaining=10.
    if policy.bay:
        remaining=max(0.,(policy.bay['entry']+policy.bay['end'])/2-policy.y*policy.sign)
    P,K,spec=orbit_camera(0.,back_m=17.74*(1-k),up_m=5.53+(13.5+min(12,remaining*1.2)-5.53)*k,
                          pitch_deg=10+80*k)
    P[1,3]+=k*policy.sign*min(5.,remaining*.5)
    return P,K,spec

def polygon(view,path,level):
    pts=np.array(path,np.float32)
    mask=np.zeros_like(view.owner)
    if len(pts)<2:return mask
    side=np.gradient(pts,axis=0)[:,::-1]*[1,-1]
    side=side/np.maximum(np.linalg.norm(side,axis=1,keepdims=True),1e-5)*.4
    strip=np.vstack([pts+side,(pts-side)[::-1]])
    uv,z=view.project(np.column_stack([strip,np.full(len(strip),level)]))
    if z.min()>.2:cv2.fillPoly(mask,[uv.round().astype('int32')],255,lineType=cv2.LINE_AA)
    return mask

@torch.inference_mode()
def parking_view(s,net,camera,policy,path):
    P,K,_=camera
    q=(cuda(P),float(K[0,0]),360,640)
    scene=DriveView(s,net)
    x,z,_=scene.query(scene.state,q)
    xy=x[33:35].permute(1,2,0)
    plane=x[35]
    near=xy.norm(dim=-1)<5.5
    img=scene.compose(net,x,z,None,torch.zeros((*z.shape,3),device=z.device,dtype=torch.uint8),pavement(x,near))
    solid,z,xy=scene.layers[0]
    # Blank asphalt texels can inherit sky or paint from a car. Use a robust
    # estimate from nearby measured floor samples, and carry detected paint
    # in the fixed odometry frame into the near-field blind region.
    floor=(~solid)&(x[14]>.5)&(xy.norm(dim=-1)<9)
    texture=x[:3].permute(1,2,0)
    if floor.any():
        base=texture[floor].median(0).values
        fallback=(x[14]<.5)&(xy.norm(dim=-1)<14)
        ground=torch.where(fallback[...,None],base,texture)
        img=torch.where((~solid&(plane<40))[...,None],(ground*255).round().clamp(0,255).byte(),img)
    if not hasattr(policy,'surfaces'):policy.surfaces=ParkedSurfaces()
    tracked=policy.surfaces.update(s,policy)
    if policy.bay:
        b=policy.bay
        c,sn=math.cos(policy.theta),math.sin(policy.theta)
        dx,dy=xy.unbind(-1)
        right=dx*c+dy*sn+policy.x
        ahead=(-dx*sn+dy*c+policy.y)*policy.sign
        lines=torch.zeros_like(near)
        extent=max([abs(int(i)) for i in policy.surfaces.memory]+[0])+.5
        cell=(right-b['x'])/b['width']
        stripe=(cell-cell.floor()-.5).abs()*b['width']<.066
        row=cell.abs()<=extent+.024
        lines|=row&stripe&(ahead>=b['entry'])&(ahead<=b['end'])
        lines|=row&((ahead-b['end']).abs()<.064)
        missing=(x[14]<.5)|near
        img=torch.where((missing&lines&~solid)[...,None],img.new_tensor([228,229,229]),img)
    # Use a z-buffer with this exact camera, including overhead views.
    view=View(ROOT,0,camera=camera)
    if not policy.bay:
        tracked=[(v,c) for v,c,_ in VisibleLayer(s).bodies]
    for vertices,colors in tracked:view.mesh(vertices,colors,2)
    cz=gpu(view.z)
    fill=(gpu(view.owner)==2)&(~solid|(z>cz+.24))
    if P[2,2]<-.9:
        # Remove magnified point splats on the upper panel of a fitted roof.
        fill|=(gpu(view.owner)==2)&(z>cz-.06)&(x[19]<.3)
    img=torch.where(fill[...,None],gpu(view.image),img)
    solid=solid|fill
    z=torch.where(fill,cz,z)
    overlay=View(ROOT,0,camera=camera)
    body=mesh()
    overlay.mesh(body[:,:,:3],body[:,:,3:],1)
    show=(gpu(overlay.owner)>0)&(~solid|(gpu(overlay.z)<z))
    blue=gpu(polygon(overlay,path,HEIGHT)).float()/255
    shadow=gpu(polygon(overlay,path,.05)).float()/255
    tint=torch.lerp(img.float()*(1-.12*shadow[...,None]),cuda([12,146,255]),.9*blue[...,None]).round().byte()
    hud=torch.where(show[...,None],gpu(overlay.image),torch.where(solid[...,None],img,tint))
    return img,hud
