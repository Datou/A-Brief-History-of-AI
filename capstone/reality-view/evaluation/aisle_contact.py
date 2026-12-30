"""Refine static silhouettes and approximate contact shading in the parking display."""
import cv2
import numpy as np
import torch
from aisle_view import Rows, parking_view as render
from drive_surface import ROOT
from geometry640_scene import View
from shared_fast import gpu

class Footprints(Rows):
    def update(self,s,p):
        self.bodies=super().update(s,p)
        for xyz,colors in self.bodies:
            # Fitted extents include mirrors, wheels and the buffer for occluded ends.
            # Estimate metal width inside those extents. Retain the observed near end.
            points=xyz.reshape(-1,3)
            coords=p.world(points[:,:2])
            low,high=coords.min(0),coords.max(0)
            center=(low+high)/2
            sign=1 if center[1]>0 else -1
            side=coords[:,0]-center[0]
            length=high[1]-low[1]
            taper=np.clip((points[:,2]-.15)/.65,0,1)
            coords[:,0]-=side*(.09+.04*taper)
            near=sign*center[1]-length*.5
            coords[:,1]-=sign*(sign*coords[:,1]-near)*.045
            c,sn=np.cos(p.theta),np.sin(p.theta)
            points[:,:2]=(coords-[p.x,p.y])@np.array([[c,sn],[-sn,c]])
            # Reduce baked-in bright side colour on vertical panels.
            normal=np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0])
            nz=abs(normal[:,2])/np.maximum(1e-6,np.linalg.norm(normal,axis=1))
            colors*=.66+.34*nz[:,None,None]
        return self.bodies

@torch.inference_mode()
def contact_view(s,net,camera,p,path):
    if not hasattr(p,'rows'):p.rows=Footprints()
    raw,hud=render(s,net,camera,p,path)
    if camera[0][2,2]>=-.92 or not p.rows.bodies:return raw,hud
    view=View(ROOT,0,camera=camera)
    footprint=np.zeros((360,640),np.uint8)
    for xyz,colors in p.rows.bodies:
        view.mesh(xyz,colors,2)
        vertex=xyz.reshape(-1,3).copy()
        vertex[:,2]=.02
        uv,z=view.project(vertex)
        if z.min()>.2:
            hull=cv2.convexHull(np.rint(uv).astype('int32'))
            cv2.fillConvexPoly(footprint,hull,255)
    # Project contact at ground height, separate from the elevated roof.
    scale=float(camera[1][0,0]/camera[0][2,3])
    radius=max(1,round(.12*scale))
    spread=cv2.dilate(footprint,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,)*2))
    shadow=cv2.GaussianBlur(spread,(0,0),max(.8,.13*scale))
    weight=gpu(shadow).float()/255
    pavement=((raw.amax(2)-raw.amin(2))<27)&(raw.amax(2)<119)
    weight*=pavement&(gpu(view.owner)==0)
    color=raw.float()*(1-.58*weight[...,None])
    # Mild antialiasing limited to the projected mesh contour.
    edge=cv2.morphologyEx(view.owner.astype(np.uint8),cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))
    smooth=torch.nn.functional.avg_pool2d(color.permute(2,0,1),3,1,1,count_include_pad=False)
    color=torch.lerp(color,smooth.permute(1,2,0),.58*(gpu(edge)>0).float()[...,None]).round().byte()
    return color,torch.where((hud==raw).all(2,keepdim=True),color,hud)


