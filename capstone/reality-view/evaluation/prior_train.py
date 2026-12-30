"""Fit two networks only on the old training clips using offline RGB-D views."""
import argparse
import json
import time
import numpy as np
import cv2
import torch
from torch.nn import functional as fn
from scipy.ndimage import distance_transform_edt

from geometry640_sensors import LOGS, CausalClip
from geometry640_scene import Scan, F, local
from geometry640_facades import envelopes
from geometry640_vehicles import fit_bodies
from prior_features import CAR_N, ROOF_N, net, vehicle_features, building_features
from prior_split import BASE, TRAIN, anchors


def label_cloud(folder,t):
    def read(tag):
        return cv2.imread(str(folder/f'{tag}-{t:05d}.png'))[:,:,::-1]
    ids=read('visible')[:,:,0]
    rgb=read('truth')/255.
    cm=read('depth')
    z=cm[:,:,0]*2.56+cm[:,:,1]*.01
    y,x=np.mgrid[:480,:640]
    xyz=np.stack([(x+.5-320)*z/475,(239.5-y)*z/475,43-z],2)
    return [(xyz[ids==k],rgb[ids==k]) for k in (2,7)]


def car_target(b,cloud):
    pts,colors=cloud
    q=local(pts,b['T'])
    l,w,h=b['size']
    sel=(abs(q[:,0])<.69*l)&(abs(q[:,1])<.66*w)&(q[:,2]>.15)
    p,c=q[sel],colors[sel]
    if len(p)<85 or np.ptp(p[:,0])<.6*l or np.ptp(p[:,1])<.68*w:
        return
    lo,hi=np.percentile(p[:,:2],[.4,99.6],axis=0)
    span=hi-lo
    if max(abs((lo+hi)/span))>.44 or span[0]<2:
        return
    height=np.percentile(p[:,2],99.5)
    sections=[]
    for i in range(CAR_N):
        a=abs((p[:,0]-lo[0])/span[0]*CAR_N-(i+.5))<.71
        if a.sum()<3:
            return
        s=p[a]
        top=np.percentile(s[:,2],88)
        width=np.ptp(np.percentile(s[:,1],[3,97]))/span[1]
        upper=s[s[:,2]>top*.9]
        roof_width=np.ptp(upper[:,1])/span[1]
        paint=np.median(c[a][s[:,2]>top*.91],0)
        sections.append([top/h,width,roof_width,*paint])
    return np.r_[span[0]/l,span[1]/w,height/h,(lo+hi)/2/[l,w],np.ravel(sections)]


def roof_target(block,cloud):
    lo,hi,h,wall,top=block
    q,rgb=cloud
    mid=(lo+hi)/2
    xy=(q[:,:2]-mid)/(hi-lo)
    xy[:,0]*=np.sign(mid[0]) or 1
    good=(abs(xy)<.505).all(1)&(q[:,2]>2)
    if good.sum()<125:
        return
    bins=np.clip(((xy[good]+.5)*ROOF_N).astype(int),0,ROOF_N-1)
    k=bins[:,0]*ROOF_N+bins[:,1]
    counts=np.bincount(k,minlength=ROOF_N**2)
    z=np.bincount(k,weights=q[good,2],minlength=ROOF_N**2)/np.maximum(counts,1)
    missing=(counts<2).reshape(ROOF_N,ROOF_N)
    if missing.mean()>.35:
        return
    idx=distance_transform_edt(missing,return_distances=False,return_indices=True)
    height=z.reshape(missing.shape)[tuple(idx)]/h
    if not .56<np.median(height)<1.68:
        return
    return np.r_[height.clip(.4,1.95).ravel(),np.median(rgb[good],0)]


def extract(name):
    folder=BASE/'supervision'/name
    path=LOGS/name
    dets=json.loads((path/'autolabel.json').read_text())['detections']
    s=CausalClip(path,detections=dets,stable_objects=True,merge_fragments=True)
    car,roof=[],[]
    for t in anchors(s.clip.n):
        scan=Scan(s,name,t,BASE,False)
        blocks=envelopes([scan],[np.eye(4,dtype=F)])
        label_c,label_b=label_cloud(folder,t)
        for b,x in vehicle_features(scan,fit_bodies([scan])):
            y=car_target(b,label_c)
            if y is not None:
                car.append(np.r_[x,y])
        for i,x in building_features(scan,blocks):
            y=roof_target(blocks[i],label_b)
            if y is not None:
                roof.append(np.r_[x,y])
    np.savez(BASE/'samples'/(name+'.npz'),car=np.array(car),roof=np.array(roof))
    print(name,len(car),len(roof),flush=True)


def train(kind):
    pairs=[]
    for n in TRAIN:
        with np.load(BASE/'samples'/(n+'.npz')) as sample:
            if len(sample[kind]):
                pairs.append(sample[kind])
    data=torch.tensor(np.vstack(pairs),dtype=torch.float32)
    assert torch.isfinite(data).all()
    x,y=data[:,:295],data[:,295:]
    center=x.mean(0)
    std=x.std(0).clamp_min(.09)
    x=((x-center)/std).clamp(-4,4)
    model=net(y.shape[1])
    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,1400,eta_min=1e-4)
    w=torch.ones_like(y[0])
    if kind=='car':
        w[:5]=4
        w[5:].view(-1,6)[:,0]=2.5
    else:
        w[-3:]=5
    for i in range(1400):
        ix=torch.randint(len(x),(64,))
        pred=model(x[ix]+torch.randn_like(x[ix])*.04)
        loss=(fn.smooth_l1_loss(pred,y[ix],beta=.07,reduction='none')*w).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if i in (0,699,1399):
            print(kind,len(x),i,float(loss.detach()),flush=True)
    model.eval()
    torch.save(dict(weights=model.state_dict(),center=center,std=std,width=y.shape[1],
                    rows=len(x),train=list(TRAIN)),BASE/(kind+'.pt'))


if __name__=='__main__':
    torch.set_num_threads(3)
    torch.manual_seed(27122026)
    cv2.setNumThreads(2)
    (BASE/'samples').mkdir(exist_ok=True)
    for name in TRAIN:
        if (BASE/'samples'/(name+'.npz')).exists():
            continue
        deadline=time.monotonic()+360
        while not (BASE/'supervision'/name/'render-checks.json').exists():
            if time.monotonic()>deadline:
                raise RuntimeError(name)
            time.sleep(2)
        extract(name)
    for kind in ('car','roof'):
        train(kind)
