"""A single calibrated FusionNet pass per packet. RV queries never update the BEV."""
import importlib.util, sys, math
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
import cv2
from shared_data import HERE, OUT, LAGS
from geometry640_sensors import orbit_camera, Clip
from bev_common import (pillarize_torch, decode_range_torch, passage_torch,
                        occupancy_evidence_torch, HALF,G,N, CLS_NAMES)

BEV=HERE.parents[1]/'bev-poc'
WEIGHT=BEV/'model/fusion-v5.pt'
spec=importlib.util.spec_from_file_location('fusion',BEV/'train-fusion.py')
tf=importlib.util.module_from_spec(spec)
spec.loader.exec_module(tf)
cv2.setNumThreads(1)
torch.set_num_threads(2)

def cuda(x):
    return torch.as_tensor(x,device='cuda',dtype=torch.float32)

def images(clip,t,lighting):
    src=OUT/'night-input'/clip.dir.name/'night' if lighting=='night' else clip.dir
    rows=[cv2.imread(str(src/path)) for path in clip.idx['frames'][t]['imgs']]
    return cuda(np.stack(rows)[:,:,:,::-1].copy())/255

def motion(clip,a,b):
    # Transform a point in ego frame a to ego frame b. CAN only.
    x=y=angle=0.
    f=clip.idx['frames']
    for i in range(a,b):
        dt=f[i+1]['t']-f[i]['t']
        v,w=[.5*dt*(f[i]['can'][k]+f[i+1]['can'][k]) for k in ('speed','yawRate')]
        x-=v*math.sin(angle+w/2)
        y+=v*math.cos(angle+w/2)
        angle+=w
    c,s=math.cos(angle),math.sin(angle)
    return cuda([[c,-s],[s,c]]),cuda([x,y])

def sample(m,coords,mode='bilinear'):
    return F.grid_sample(m[None],coords[None],mode=mode,align_corners=False)[0]

def pixels(h,w):
    y,x=torch.meshgrid(torch.arange(h,device='cuda'),torch.arange(w,device='cuda'),indexing='ij')
    return torch.stack([x+.5,y+.5],-1)

def lookup(img,d,focal):
    # Co-located calibrated ring, right/ahead/up.
    x,y,z=d.unbind(-1)
    sector=(torch.atan2(x,y)*(3/math.pi)).round()
    a=sector*(math.pi/3)
    depth=(x*a.sin()+y*a.cos()).clamp_min(.01)
    u=(x*a.cos()-y*a.sin())/depth*focal+240
    v=144-z/depth*focal
    grid=torch.stack([(u.clamp(.5,479.5)+480*(sector%6))/1440-1,v.clamp(.5,287.5)/144-1],-1)
    return sample(img,grid).permute(1,2,0), (v>=0)&(v<288)

def warp(old,R,offset):
    xy=(pixels(N,N)-N/2)*cuda([G,-G])
    src=xy@R.T+offset
    return sample(old,src/cuda([HALF,-HALF]))

class Backbone:
    def __init__(self):
        ck=torch.load(WEIGHT,map_location='cpu',weights_only=False)
        assert ck['classes']==CLS_NAMES or list(ck['classes'])==CLS_NAMES
        m=tf.FusionNet(len(CLS_NAMES))
        m.load_state_dict(ck['state'])
        self.m=m.eval().cuda().requires_grad_(False)
        self.frustum={}

    def frame(self,clip,t,lighting):
        cams=images(clip,t,lighting)
        lidar=clip.lidar
        tab=torch.as_tensor(clip.tab,device='cuda')
        raw=torch.as_tensor(clip.range_image(t).astype(np.int32),device='cuda')
        pts=decode_range_torch(raw,tab,lidar)
        c,f,m=pillarize_torch(pts)
        pas=passage_torch(raw,lidar).float()[None,None]/8
        evidence=occupancy_evidence_torch(raw,tab,lidar)
        net=self.m
        bev=net.lidar_bev([c],[f],[m])
        logits,_,s0=net.lidar_logits(bev,pas)
        # Same convolution weights for six cameras. Rotate the lifted grid per extrinsic.
        cal=clip.calib[0]
        assert all((k['yaw']%360,k['w'],k['h'])==(i*60,480,288) and
          np.allclose(np.array(k['c2e'])[:,3],[0,lidar['mountAhead'],lidar['mountHeight']]) for i,k in enumerate(clip.calib))
        key=(cal['fovY'],lidar['mountHeight'])
        if key not in self.frustum:
            idx,ok,_,focal,*_=tf.build_frustum(dict(w=480,h=288,fov=key[0],eyeLeft=0,
                eyeForward=0,eyeHeight=key[1]))
            self.frustum[key]=(idx.cuda(),ok.cuda().float(),focal)
        net.frustum_idx,net.frustum_ok,focal=self.frustum[key]
        lift,_=net.lift(((cams-cuda(tf.IMG_MEAN))/cuda(tf.IMG_STD)).permute(0,3,1,2))
        xy=(pixels(N,N)-N/2)*cuda([G,-G])-cuda([0,lidar['mountAhead']])
        rot=cuda(np.stack([np.array(k['c2e'])[:2,[0,2]] for k in clip.calib]))
        grid=(xy.reshape(1,-1,2)@rot).reshape(6,N,N,2)/cuda([HALF,-HALF])
        cam=F.grid_sample(lift,grid,align_corners=False).sum(0,keepdim=True)
        fused=net.fuse(torch.cat([cam,s0,pas],1))[0]
        pano=cams.permute(3,1,0,2).reshape(3,288,2880)
        return fused,logits[0],pas[0,0],evidence,pano,focal,raw

    @torch.no_grad()
    def encode(self,clip,t,lighting):
        origin=cuda([0,clip.lidar['mountAhead'],clip.lidar['mountHeight']])
        tab=cuda(clip.tab)
        history=[]
        packets=[]
        assert clip.lidar['verticalFovDeg']==[-22.5,22.5]
        for lag in LAGS:
            u,l,pas,ev,img,focal,raw=self.frame(clip,t-lag,lighting)
            R,off=motion(clip,t-lag,t)
            z=raw.float()*clip.lidar['range']/65535.
            packets.append((R,off,img,z))
            pts=tab*z[...,None]+origin
            xy=(pts[...,:2]-off)@R
            col,valid=lookup(img,tab,focal)
            local_sem=(l+self.m.head(u[None])[0]).argmax(0)
            labels=sample(local_sem.float()[None],pts[...,:2]/cuda([HALF,-HALF]),'nearest')[0]
            dyn=(labels>=2)&(labels<=4)
            keep=valid&(z>1)&(pts[...,2]>.16)
            if lag:
                keep &= ~F.max_pool2d(dyn.float()[None,None],5,1,2)[0,0].bool()
                u=warp(u,R,off)
            history.append((u,torch.cat([xy,pts[...,2:],col,labels[...,None]],-1)[keep]))
        # Residual memory with a current-frame dynamic gate.
        old=(history[0][0]+2*history[1][0])/3
        alpha=.22*(~F.max_pool2d(((local_sem>=2)&(local_sem<=4)).float()[None],5,1,2)[0].bool())
        temporal=u+alpha*(old-u)
        sem=(l+self.m.head(temporal[None])[0]).argmax(0)
        occ=self.m.occ_head(temporal[None])[0].argmax(0)+1
        drive=torch.stack([torch.where(pas>0,sem,0),torch.where(ev,occ,0)]).byte()
        rawdrive=torch.stack([torch.where(pas>0,local_sem,0),
            torch.where(ev,self.m.occ_head(u[None])[0].argmax(0)+1,0)]).byte()
        return dict(shared=temporal,drive=drive,current=rawdrive,pano=img,focal=focal,origin=origin,
                    packets=packets,dirs=tab,ranges=z,points=torch.cat([h[1] for h in history]),
                    sky=img[:,:10].flatten(1).median(1).values)

def sensor_query(clip,t,j):
    # The next packet supplies targets only. Transform its calibrated camera to t.
    R,o=motion(clip,t,t+1)
    P=torch.eye(4,device='cuda')
    P[:3]=cuda(clip.calib[j]['c2e'])
    P[:2]=R@P[:2]
    P[:2,3]+=o
    return P,144/math.tan(math.radians(clip.calib[j]['fovY']/2)),288,480

def orbit(yaw,**kw):
    P,K,_=orbit_camera(yaw,**kw)
    return cuda(P),float(K[0,0]),360,640

def rays(query):
    P,f,h,w=query
    xy=(pixels(h,w)-cuda([w/2,h/2]))/f
    return torch.cat([xy,torch.ones_like(xy[...,:1])],-1)@P[:3,:3].T

def project(points,query):
    P,f,h,w=query
    q=(points-P[:3,3])@P[:3,:3]
    z=q[:,2]
    xy=(q[:,:2]*f/z.clamp_min(.2)[:,None]+cuda([w/2,h/2])).floor().long()
    x,y=xy.T
    good=(x>=0)&(y>=0)&(x<w)&(y<h)&(z>.3)
    return good,(y*w+x)[good],z[good]

def scatter(points,query,cut=False):
    P,f,h,w=query
    good,idx,z=project(points[:,:3],query)
    s=points[good]
    # Only foreground static returns inside the viewing corridor. Protect road users.
    if cut:
        eye=P[:3,3]
        segment=cuda([0,0,1])-eye
        u=((s[:,:3]-eye)@segment)/segment.square().sum()
        distance=(s[:,:3]-eye-u[:,None]*segment).norm(dim=1)
        static=(s[:,6]>=8)
        hide=static&(u>0)&(u<1)&(distance<3.4)&(s[:,2]>.55)
        idx,z,s=idx[~hide],z[~hide],s[~hide]
    # Depth sort with a stable point ID tie-breaker.
    chosen=torch.full((h*w,),torch.inf,device='cuda')
    chosen.scatter_reduce_(0,idx,z,'amin')
    order=torch.arange(len(z),device='cuda')
    loc=torch.full((h*w,),len(z),device='cuda',dtype=torch.long)
    loc.scatter_reduce_(0,idx,torch.where(z==chosen[idx],order,len(z)),'amin')
    return torch.cat([s,s.new_zeros(1,7)])[loc].reshape(h,w,7),chosen.reshape(h,w)

def features(state,query,cut=False):
    P,f,h,w=query
    ray=rays(query)
    origin=state['origin']
    # Sample ground-plane camera features and far directions, without a mesh.
    dz=ray[...,2]
    length=(P[2,3]-.05)/(-dz).clamp_min(.001)
    ground=P[:3,3]+length[...,None]*ray
    d=state['ranges']
    dirs=state['dirs']
    ground_hits=(d>1)&((origin[2]+d*dirs[...,2]).abs()<.18)
    rgb=ground.new_zeros(h,w,3)
    visible=torch.zeros_like(dz,dtype=torch.bool)
    for R,off,img,ranges in reversed(state['packets']):
        vec=torch.cat([ground[...,:2]@R.T+off,ground[...,2:]],-1)-origin
        col,inframe=lookup(img,vec,state['focal'])
        angle=torch.atan2(vec[...,0],vec[...,1])/(2*math.pi)
        elev=torch.atan2(vec[...,2],vec[...,:2].norm(dim=-1))
        v=((elev*(4/math.pi)+.5)*(len(d)-1)).round().long().clamp(0,len(d)-1)
        a=(angle*d.shape[1]).round().long()%d.shape[1]
        r=ranges[v,a]
        valid=(origin[2]+r*dirs[v,a,2]).abs()<.18
        valid &= (r>vec.norm(dim=-1)*.88)&inframe&(dz<0)&~visible
        rgb=torch.where(valid[...,None],col,rgb)
        visible |= valid
    # Robust lateral profile for road texels with no RGB support.
    gc,ok=lookup(state['pano'],dirs,state['focal'])
    bins=lambda x:(x*4+128).long().clamp(0,255)
    a=ground_hits&ok
    keys=bins((dirs[...,0]*d)[a])
    accum=rgb.new_zeros(256,4)
    accum.index_add_(0,keys,F.pad(gc[a],(0,1),value=1))
    accum=F.avg_pool1d(accum.T[None],7,1,3)[0].T
    profile=accum[:,:3]/accum[:,3:].clamp_min(1)
    profile[accum[:,3]<1]=accum[:,:3].sum(0)/accum[:,3].sum().clamp_min(1)
    base=torch.where(visible[...,None],rgb,profile[bins(ground[...,0])])
    base=torch.where((dz>=0)[...,None],state['sky'],base)
    # A near object in the input camera must not be echoed at infinity.
    distant=ray*110+P[:3,3]-origin
    far,ok=lookup(state['pano'],distant,state['focal'])
    az=torch.atan2(distant[...,0],distant[...,1])/(2*math.pi)
    el=torch.atan2(distant[...,2],distant[...,:2].norm(dim=-1))
    dist=d[((el*4/math.pi+.5)*(len(d)-1)).round().long().clamp(0,len(d)-1),
           (az*d.shape[1]).round().long()%d.shape[1]]
    blocked=F.max_pool2d(((dist>0)&(dist<50)).float()[None],7,1,3)[0].bool()
    far=torch.where((ok&~blocked&(dz.abs()<.12))[...,None],far,base)
    hit,z=scatter(state['points'],query,cut)
    # Gather local point features for sparse query rays.
    known=z.isfinite()
    current=known.float()[None,None]
    ids=torch.arange(h*w,device='cuda').reshape(h,w)
    for radius in (3,2,1):
        mask,index=F.max_pool2d(current,radius*2+1,1,radius,return_indices=True)
        ids=torch.where((mask[0,0]>0)&~known,index[0,0],ids)
    near=hit.reshape(-1,7)[ids]
    depth=z.flatten()[ids]
    xy=torch.where(depth.isfinite()[...,None],near[...,:2],ground[...,:2])
    bev=state['shared'].reshape(12,8,N,N).mean(1)
    context=sample(bev,xy/cuda([HALF,-HALF])).permute(1,2,0).asinh()
    dyn=(near[...,6]>=2)&(near[...,6]<=4)
    data=torch.cat([base,near[...,3:6],far,state['sky'].expand(h,w,3),
        torch.stack([known,depth.isfinite(),visible,dz,depth.clamp_max(80)/80,
                     near[...,2]/8,dyn,near[...,6]/10],-1),context],-1)
    return data.permute(2,0,1),depth,dyn

class RV(nn.Module):
    """Per-ray mixture decoder with residual RGB and auxiliary inverse depth."""
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(32,40,3,padding=1),nn.SiLU(),
            nn.Conv2d(40,40,3,padding=2,dilation=2),nn.SiLU(),
            nn.Conv2d(40,32,3,padding=4,dilation=4),nn.SiLU(),
            nn.Conv2d(32,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,8,1))
    def forward(self,x):
        y=self.net(x)
        # Only let a sample contribute along a ray with point support.
        logits=y[:,:4].clone()
        logits[:,1]+=4*x[:,12]+1.8*x[:,13]-15*(1-x[:,13])
        w=logits.softmax(1)
        rgb=(w[:,:,None]*x[:,:12].unflatten(1,(4,3))).sum(1)
        return (rgb+.16*y[:,4:7].tanh()).clamp(0,1),y[:,7:8].sigmoid()

