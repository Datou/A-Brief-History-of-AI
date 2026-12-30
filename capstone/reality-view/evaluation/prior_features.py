"""Partial LiDAR profiles, camera colors and small continuous shape predictors."""
import numpy as np
import torch
from torch import nn
from geometry640_scene import F, local

CAR_N=20
ROOF_N=12


def sensor_cloud(s):
    good=(s.measured_range>1)&s.valid_rgb[::2,::2]
    xyz=s.unit[::2,::2][good]*s.measured_range[good,None]+s.origin
    rgb=s.color[::2,::2][good].astype(F)/255
    return xyz,rgb


def encode(p,c,scale,kind,observer):
    # No IDs, clip names, camera target parameters or absolute map coordinates.
    d=np.array(scale,F)
    norm=p/d
    params=[*(d/([6,2.4,2.5] if kind=='car' else [14,14,10])),
            *(observer[:2]/(np.linalg.norm(observer[:2])+.001)),np.log1p(len(p))/9]
    features=[params,np.percentile(c,[20,50,80],axis=0).ravel()]
    for axis,n in [(0,12),(1,8),(2,8)]:
        k=np.clip(((norm[:,axis]+(.5 if axis!=2 else 0))*n).astype(int),0,n-1)
        for i in range(n):
            a=k==i
            if a.sum()<2:
                features.append(np.zeros(10))
            else:
                pts=norm[a]
                features.append(np.r_[1,pts.min(0),pts.max(0),c[a].mean(0)])
    return np.concatenate(features).astype(F)


def vehicle_features(s,bodies):
    xyz,rgb=sensor_cloud(s)
    for b in bodies:
        if b['bike']:
            continue
        d=np.asarray(b['size'],F)
        q=local(xyz,b['T'])
        keep=(abs(q[:,0])<d[0]/2+.18)&(abs(q[:,1])<d[1]/2+.12)
        keep&=(q[:,2]>.17)&(q[:,2]<d[2]+.14)
        if keep.sum()>=20:
            yield b,encode(q[keep],rgb[keep],d,'car',local(s.origin,b['T']))


def building_features(s,blocks):
    xyz,rgb=sensor_cloud(s)
    for i,(lo,hi,h,wall,top) in enumerate(blocks):
        center=(lo+hi)/2
        dim=np.r_[hi-lo,h]
        if min(dim[:2])<2.4:
            continue
        q=xyz.copy()
        q[:,:2]-=center
        keep=(np.abs(q[:,:2])<dim[:2]/2+.62).all(1)&(q[:,2]>1.)&(q[:,2]<h+3)
        if keep.sum()<65:
            continue
        # Canonicalize both sides of street to have the observed wall at -x.
        sign=np.sign(center[0]) or 1
        q[:,0]*=sign
        yield i,encode(q[keep],rgb[keep],dim,'roof',np.array([-abs(center[0]),-center[1]]))


def net(width):
    return nn.Sequential(nn.Linear(295,160),nn.SiLU(),nn.Dropout(.12),
                         nn.Linear(160,128),nn.SiLU(),nn.Linear(128,width))


def predictor(kind):
    from prior_split import BASE,TRAIN
    state=torch.load(BASE/(kind+'.pt'),map_location='cpu',weights_only=True)
    assert state['train']==list(TRAIN)
    model=net(state['width'])
    model.load_state_dict(state['weights'])
    model.eval()

    @torch.inference_mode()
    def predict(x):
        v=((torch.from_numpy(x)-state['center'])/state['std']).clamp(-4,4)
        y=model(v[None]).numpy()[0]
        assert np.isfinite(y).all()
        return y
    return predict
