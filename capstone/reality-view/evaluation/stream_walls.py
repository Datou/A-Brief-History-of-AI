"""Whole-facade display culling. No ground-truth inputs or modification of the driving BEV."""
from copy import copy
import cv2
import numpy as np
import torch
from shared_model import G,N,project,F
from shared_stream import SurfaceScene
from shared_fast import gpu,rig

MODES=('road','all','local')

def structures(points,protected):
    # Cluster contiguous elevated surfaces in ego-space. Fill down to the
    # pavement only for matching columns. Never include a protected return.
    xy=torch.floor(points[:,:2]/G+N).long()
    in_grid=((xy>=0)&(xy<2*N)).all(1)
    kind=points[:,6]
    eligible=in_grid&~protected&((kind<2)|(kind==8))
    core=eligible&(points[:,2]>.4)
    uv=xy.clamp(0,2*N-1)
    cells=uv[:,1]*(2*N)+uv[:,0]
    occupied=torch.zeros((2*N)**2,dtype=torch.uint8,device=points.device)
    occupied[cells[core]]=1
    grid=occupied.view(2*N,2*N).cpu().numpy()
    count,ids,stats,_=cv2.connectedComponentsWithStats(cv2.dilate(grid,np.ones((3,3),np.uint8)))
    labels=gpu(ids).flatten()[cells].long()
    high=core&(kind==8)&(points[:,2]>1.)
    votes=torch.bincount(labels[high],minlength=count)
    # Require spatial extent as well as semantic votes. Thin posts are not buildings.
    extent=gpu(stats[:,2:4].max(axis=1).copy())
    accepted=(votes>0)&(extent>=10)
    accepted[0]=False
    return torch.where(eligible&accepted[labels],labels,0),count

def targets(state):
    drive=state['drive'][0]
    y,x=torch.where((drive>=2)&(drive<=6))
    xy=torch.stack([(x+.5-N/2)*G,(N/2-y-.5)*G],1)
    return F.pad(xy,(0,1),value=.06)

def select(points,labels,count,road,yaw):
    q,_,ez,*_=rig(yaw)
    h,w=ez.shape
    _,idx,z=project(road,q)
    # A wall qualifies only if it is closer than a projected road/actor cell
    # or the ego silhouette. Expand sparse BEV centre samples by a small radius.
    ref=ez.new_zeros(h*w)
    ref.scatter_reduce_(0,idx,z,'amax')
    target=F.max_pool2d(ref.view(1,h,w),13,1,6)[0]
    target=torch.maximum(target,torch.where(ez.isfinite(),ez,0))
    visible,idx,z=project(points[:,:3],q)
    group=labels[visible]
    mask=(group>0)&(z+.15<target.flatten()[idx])
    # Count unique screen samples rather than repeated historical returns.
    keys=torch.unique(group[mask]*(h*w)+idx[mask])
    votes=torch.bincount(keys//(h*w),minlength=count)
    active=votes>=12
    active[0]=False
    return active[labels]

class RoadScene(SurfaceScene):
    @torch.inference_mode()
    def __init__(self,state,net):
        super().__init__(state,net)
        self.groups,self.count=structures(self.state['points'],self.protected)
        self.road=targets(state)
        self.last_hidden=0

    @torch.inference_mode()
    def render(self,yaw,mode='road'):
        self.last_hidden=0
        if mode=='local':return super().render(yaw)
        if mode not in ('road','all'): raise ValueError(mode)
        points=self.state['points']
        hide=(self.groups>0) if mode=='all' else select(points,self.groups,self.count,self.road,yaw)
        self.last_hidden=int(hide.sum())
        if not self.last_hidden:return super().render(yaw)
        assert not (hide&self.protected).any()
        # Re-render from scratch using a temporary point set. Keep the original
        # scene alive for the next camera angle. Local cut remains for trees and poles.
        view=copy(self)
        view.state=dict(self.state,points=points[~hide])
        view.protected=self.protected[~hide]
        return SurfaceScene.render(view,yaw)

