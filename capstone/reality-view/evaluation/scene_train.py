"""Hybrid SceneStudent v2. Yaw is only used for projection supervision."""
import json
import time
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scene_features import OUT, BODY_SCALE, SHAPES, W, H
from geometry640_sensors import orbit_camera

TRAIN_YAWS=(-45,0,120)


class SceneStudent(nn.Module):
    def __init__(self):
        super().__init__()
        def head(n):
            return nn.Sequential(nn.Linear(301,96),nn.SiLU(),nn.Dropout(.15),
                                 nn.Linear(96,64),nn.SiLU(),nn.Linear(64,n))
        self.body=head(13+len(SHAPES))
        self.roof=head(8)
        self.road=nn.Sequential(nn.Conv2d(8,16,3,padding=1),nn.SiLU(),
            nn.Conv2d(16,16,3,padding=2,dilation=2),nn.SiLU(),
            nn.Conv2d(16,16,3,padding=4,dilation=4),nn.SiLU(),
            nn.Conv2d(16,4,1))
        for key in ('b','r'):
            self.register_buffer(key+'mean',torch.zeros(301))
            self.register_buffer(key+'std',torch.ones(301))

    def forward(self,b,r,x):
        body=self.body(((b-self.bmean)/self.bstd).clamp(-4,4))
        roof=self.roof(((r-self.rmean)/self.rstd).clamp(-4,4))
        p=self.road(x)
        valid=x[:,3:4]
        filled=x[:,4:7]+.28*p[:,:3].tanh()
        color=x[:,:3]*valid+(1-valid)*filled.clamp(0,1)
        return body,roof,color,p[:,3:4]


def read(split):
    files=sorted((OUT/'features'/split).glob('*.npz'))
    data={k:[] for k in ('bx','rx','by','ry','maps')}
    for f in files:
        with np.load(f) as d:
            for k in ('bx','rx','by','ry'):
                data[k].append(torch.from_numpy(d[k]))
            data['maps'].append(torch.from_numpy(np.dstack((d['road'],d['gt']))))
    data={k:(torch.stack(v) if k=='maps' else torch.cat(v)).cuda() for k,v in data.items()}
    return data,[p.stem for p in files]


def boxes(d,y,cam):
    # Project oriented 3D box corners into three fixed training views.
    dim=y[:,14:17]+d[:,2:5]
    x,z=y[:,17:19].unbind(1)
    axes=torch.stack((x,z,-z,x),1).reshape(-1,2,2)
    vec=d.new_tensor([[i,j,k] for i in (-.5,.5) for j in (-.5,.5) for k in (0.,1.)])
    q=dim[:,None]*vec
    xy=(q[:,:,:2]+d[:,None,:2])@axes+y[:,None,19:21]
    world=torch.cat((xy,q[:,:,2:]),2)
    p=(world[:,None]-cam[None,:,:3,3][:,:,None])@cam[:,:3,:3]
    return p[:,:,:,:2]/p[:,:,:,2:].clamp_min(3),p[:,:,:,2:]>3


def patches(m,n):
    ids=torch.randint(len(m),(n,1,1),device='cuda')
    a=torch.arange(80,device='cuda')
    y=torch.randint(H-79,(n,1,1),device='cuda')+a[None,:,None]
    x=torch.randint(W-79,(n,1,1),device='cuda')+a[None,None,:]
    return m[ids,y,x].permute(0,3,1,2).float()/255


def losses(model,data,tiles,cam):
    x=tiles[:,:8].clone()
    if model.training:
        mask=F.interpolate((torch.rand(len(x),1,10,10,device=x.device)>.12).float(),scale_factor=8)
        x[:,:4]*=mask
        x[:,7:8]*=mask
    b,r,color,line=model(data['bx'],data['rx'],x)
    by,ry=data['by'],data['ry']
    scale=b.new_tensor(BODY_SCALE)
    uv,ok=boxes(by[:,:13]*scale,by,cam)
    out,_=boxes(b[:,:13]*scale,by,cam)
    reprojection=((out-uv).abs()*ok).sum()/ok.sum().clamp_min(1)
    body=F.smooth_l1_loss(b[:,:13],by[:,:13],beta=.15)+.25*F.cross_entropy(b[:,13:],by[:,13].long())+4*reprojection
    roof=F.binary_cross_entropy_with_logits(r[:,6],ry[:,6],pos_weight=r.new_tensor(2.))
    roof+=((F.smooth_l1_loss(r[:,:6],ry[:,:6],beta=.1,reduction='none').mean(1)+
           .25*F.binary_cross_entropy_with_logits(r[:,7],ry[:,7],reduction='none'))*ry[:,6]).sum()/ry[:,6].sum().clamp_min(1)
    truth,seen,lane=tiles[:,8:11],tiles[:,11:12],tiles[:,12:]
    w=seen*(1-x[:,3:4])*(1+5*lane)
    rgb=((color-truth).abs().mean(1,keepdim=True)*w).sum()/w.sum().clamp_min(1)
    mark=(F.binary_cross_entropy_with_logits(line,lane,pos_weight=line.new_tensor(12.),reduction='none')*seen).mean()
    return torch.stack((body,roof,4*rgb,mark))


def train(steps=1000):
    torch.set_num_threads(3)
    torch.manual_seed(294300)
    train,files=read('train')
    val,vfiles=read('val')
    assert len(files)==25 and len(vfiles)==6
    assert not {s.split('-f')[0] for s in files}&{s.split('-f')[0] for s in vfiles}
    cam=torch.tensor(np.stack([orbit_camera(a)[0] for a in TRAIN_YAWS]),device='cuda')
    model=SceneStudent().cuda()
    for k in ('b','r'):
        getattr(model,k+'mean').copy_(train[k+'x'].mean(0))
        getattr(model,k+'std').copy_(train[k+'x'].std(0).clamp_min(.04))
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.0001)
    best=float('inf')
    log=[]
    tiles=patches(val['maps'],128)
    tic=time.perf_counter()
    for i in range(1,steps+1):
        model.train()
        parts=losses(model,train,patches(train['maps'],20),cam)
        opt.zero_grad(set_to_none=True)
        parts.sum().backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        if i==1 or i%50==0:
            model.eval()
            with torch.no_grad():
                v=losses(model,val,tiles,cam)
            record=dict(step=i,train=parts.detach().tolist(),val=v.tolist(),seconds=time.perf_counter()-tic)
            print(record,flush=True)
            log.append(record)
            if float(v.sum())<best:
                best=float(v.sum())
                torch.save(dict(weights=model.state_dict(),step=i,train=files,val=vfiles,
                                yaws=list(TRAIN_YAWS)),OUT/'scene_student.pt')
    (OUT/'train.json').write_text(json.dumps(log,indent=2))


if __name__=='__main__':
    train()
