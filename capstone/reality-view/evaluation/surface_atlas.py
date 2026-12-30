"""Local, rolling ground colour map from calibrated camera rays and LiDAR visibility."""
import math
import torch
from torch.nn import functional as F
from shared_model import cuda, lookup

class SurfaceAtlas:
    span=1024
    resolution=.05

    def __init__(self):
        self.center=None

    def recenter(self,x,y):
        # Move by whole pixels only. Keep subpixel paint details stable under turns.
        n=self.span
        c=(round(x/self.resolution),round(y/self.resolution))
        if self.center is None:
            self.center=c
            self.data=torch.zeros((n,n,4),device='cuda')
            d=torch.arange(-300,301,device=self.data.device)
            self.v,self.u=torch.meshgrid(d,d,indexing='ij')
        delta=[a-b for a,b in zip(c,self.center)]
        if max(map(abs,delta))>n//2-302:
            self.data=torch.roll(self.data,(-delta[1],-delta[0]),(0,1))
            for axis,step in enumerate(reversed(delta)):
                if step>0:self.data.narrow(axis,max(0,n-step),min(n,step)).zero_()
                if step<0:self.data.narrow(axis,0,min(n,-step)).zero_()
            self.center=c
        return c

    def update(self,s,p):
        gx,gy=self.recenter(p.x,p.y)
        x=(self.u+gx)*self.resolution-p.x
        y=(self.v+gy)*self.resolution-p.y
        c,sn=math.cos(p.theta),math.sin(p.theta)
        u,v=x*c-y*sn,x*sn+y*c
        r=s['ranges']
        ox,oy,oz=s['origin']
        a,b=u-ox,v-oy
        dist=(a.square()+b.square()).sqrt().clamp_min(.01)
        j=(torch.atan2(a,b)*r.shape[1]/(2*math.pi)).round().long()%r.shape[1]
        def test(h):
            el=torch.atan2(h-oz,dist)
            i=((el*4/math.pi+.5)*(len(r)-1)).round().long().clamp(0,len(r)-1)
            observed=r[i,j]
            z=oz+s['dirs'][i,j,2]*observed
            visible=(el>-.391)&(observed>.95*dist)&(observed<1.16*dist+.18)
            return z,visible
        z,ok=test(.011)
        raised,seen=test(.155)
        low=ok&(z.abs()<.065)
        high=seen&((raised-.155).abs()<.082)&~low
        height=torch.where(high,raised,.011)
        ray=torch.stack([a,b,height-oz],2)
        col,inframe=lookup(s['pano'],ray,s['focal'])
        valid=(low|high)&inframe
        confidence=valid.float()*((16-dist)/11).clamp(.025,1).square()
        # Avoid colour leaks on discontinuities of the measured free-space mask.
        confidence*=1-.94*F.max_pool2d((~valid)[None].float(),5,1,2)[0]
        ix=gx-self.center[0]+self.span//2-300
        iy=gy-self.center[1]+self.span//2-300
        tile=self.data[iy:iy+601,ix:ix+601]
        prior=tile[:,:,3]
        alpha=confidence/(confidence+prior*3).clamp_min(1e-6)
        tile[:,:,:3].lerp_(col,alpha[:,:,None])
        prior.copy_(torch.maximum(prior*.995,confidence))

    def project(self,p,xy,fallback):
        c,sn=math.cos(p.theta),math.sin(p.theta)
        x,y=xy.unbind(-1)
        u=(x*c+y*sn+p.x)/self.resolution-self.center[0]
        v=(-x*sn+y*c+p.y)/self.resolution-self.center[1]
        grid=(torch.stack([u,v],-1)+.5)*(2/self.span)
        data=self.data.permute(2,0,1)
        valid=(data[3:]>0).float()
        rgb=torch.cat([data[:3],valid],0)
        def sample(t):
            return F.grid_sample(t[None],grid[None],align_corners=False)[0].permute(1,2,0)
        value=sample(rgb)
        # Fill narrow holes only from nearby supported texels.
        reduced=F.avg_pool2d(rgb,8,8)
        wide=sample(F.avg_pool2d(reduced,7,1,3))
        fallback=torch.where(wide[:,:,3:]>.15,wide[:,:,:3]/wide[:,:,3:].clamp_min(.01),fallback)
        low=sample(F.avg_pool2d(rgb,9,4,4))
        filled=torch.where(low[:,:,3:]>.22,low[:,:,:3]/low[:,:,3:].clamp_min(.01),fallback)
        return torch.where(value[:,:,3:]>.95,value[:,:,:3]/value[:,:,3:].clamp_min(.01),filled)


    def upper_update(self,s,p):
        # Keep one elevated, measured surface per decimetre cell. The camera
        # position changes during parking, so many canopy sides become visible.
        c,sn=math.cos(p.theta),math.sin(p.theta)
        q=s['points']
        # A colour sample on the skyline can come from behind the LiDAR return.
        # Reject the sky colour and moving object labels from long-term memory.
        valid=(q[:,3:6]-s['sky']).abs().amax(1)>.13
        valid &= ~((q[:,6]>=2)&(q[:,6]<=4))
        q=q[valid&(q[:,2]>2.35)&(q[:,2]<10)&(q[:,:2].abs().amax(1)<22)]
        a,b=q[:,0],q[:,1]
        u,v=a*c+b*sn+p.x,-a*sn+b*c+p.y
        pts=torch.cat([u[:,None],v[:,None],q[:,2:6]],1)
        if hasattr(self,'upper'):
            pts=torch.cat([self.upper,pts])
        # World-fixed voxel keys prevent resampling drift under odometry.
        x=(pts[:,0]*10).floor().long()-round(p.x*10)+240
        y=(pts[:,1]*10).floor().long()-round(p.y*10)+240
        keep=(x>=0)&(x<480)&(y>=0)&(y<480)
        ids=(y*480+x)[keep]
        pts=pts[keep]
        z=pts[:,2]
        best=z.new_zeros(480*480)
        best.scatter_reduce_(0,ids,z,reduce='amax')
        idx=torch.arange(len(z),device=z.device)
        source=ids.new_full((480*480,),-1)
        source.scatter_reduce_(0,ids,torch.where(z==best[ids],idx,-1),reduce='amax')
        self.upper=pts[source[source>=0]]

    def upper_view(self,p,camera,img,solid,z):
        from shared_model import project
        c,sn=math.cos(p.theta),math.sin(p.theta)
        a,b=self.upper[:,0]-p.x,self.upper[:,1]-p.y
        pts=torch.stack([a*c-b*sn,a*sn+b*c,self.upper[:,2]],1)
        P,K,_=camera
        valid,ids,depth=project(pts,(cuda(P),float(K[0,0]),360,640))
        color=self.upper[valid,3:]
        near=z.new_full((360*640,),torch.inf)
        near.scatter_reduce_(0,ids,depth,reduce='amin')
        support=(depth<=near[ids]+.05)
        values=z.new_zeros((360*640,5))
        samples=torch.cat([color,depth[:,None],torch.ones_like(depth[:,None])],1)
        values.index_add_(0,ids,samples*support[:,None])
        values=values.view(360,640,5).permute(2,0,1)
        tight=F.avg_pool2d(values,5,1,2)
        broad=F.avg_pool2d(values,17,1,8)
        fill=torch.where(tight[4:]>.04,tight,broad)
        rgbd=fill[:4]/fill[4:].clamp_min(.00001)
        visible=((tight[4]>.065)|(broad[4]>.048))&(~solid|(rgbd[3]<z+.65))
        rgb=(rgbd[:3].permute(1,2,0)*255).round().clamp(0,255).byte()
        return torch.where(visible[...,None],rgb,img),solid|visible,torch.where(visible,rgbd[3],z)

