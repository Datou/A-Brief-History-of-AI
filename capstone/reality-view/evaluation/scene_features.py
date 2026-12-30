"""View-independent features. Only the offline builder loads teacher packages."""
import cv2
import numpy as np
import torch

from scene_packet import OUT, W, H, ground, unpack, load, plan, markings
from geometry640_scene import local
from geometry640_vehicles import fit_bodies, fit_people
from prior_features import encode, sensor_cloud

SHAPES=('saloon','compact','crossover','hatch','long','truck','bus','bike')
BODY_SCALE=np.array([.6,.3,2,.2,.25,.15,.15,85,85,85,160,160,160],np.float32)
ROOF_SCALE=np.array([.5,3,1,1,2,2],np.float32)


def road_features(scans,poses):
    # Three taps including the latest. The teacher can use up to ten.
    ids=sorted(set([0,len(scans)//2,len(scans)-1]))
    rgb,src=ground([scans[i] for i in ids],[poses[i] for i in ids])
    profile=np.zeros((W,3),np.float32)
    good=(src>0).sum(0)>8
    if not good.any():
        raise ValueError('No road observations')
    for i in np.flatnonzero(good):
        values=rgb[:,i][src[:,i]>0]
        profile[i]=np.percentile(values,65,axis=0)
    for c in range(3):
        profile[:,c]=np.interp(np.arange(W),np.flatnonzero(good),profile[good,c])
    profile=cv2.GaussianBlur(profile[None],(3,1),.6)[0].astype(np.uint8)
    return np.dstack((rgb,255*(src>0).astype('uint8'),
                      np.broadcast_to(profile,(H,W,3)),markings(rgb,src)*255))


def objects(scans,blocks):
    s=scans[-1]
    xyz,rgb=sensor_cloud(s)
    bodies=fit_bodies(scans)+fit_people(scans)
    bx,rx=[],[]
    for b in bodies:
        dim=np.asarray(b['size'],np.float32)
        q=local(xyz,b['T'])
        ok=(abs(q[:,:2])<dim[:2]/2+.18).all(1)&(q[:,2]>.15)&(q[:,2]<dim[2]+.16)
        src=local(s.origin,b['T'])
        feat=encode(q[ok],rgb[ok],dim,'car',src) if ok.any() else np.zeros(295)
        bx.append(np.r_[feat,b['color']/255,b['cabin'],float(b['bike'])])
    for lo,hi,z,wall,top in blocks:
        center=(lo+hi)/2
        dim=np.r_[hi-lo,z]
        q=xyz.copy()
        q[:,:2]-=center
        ok=(abs(q[:,:2])<dim[:2]/2+.62).all(1)&(q[:,2]>1)&(q[:,2]<z+3)
        q[:,0]*=np.sign(center[0]) or 1
        feat=encode(q[ok],rgb[ok],dim,'roof',np.array([-abs(center[0]),-center[1]])) if ok.any() else np.zeros(295)
        rx.append(np.r_[feat,wall/255,top/255])
    return bodies,np.asarray(bx,'f').reshape(-1,301),np.asarray(rx,'f').reshape(-1,301)


def roof_base(block):
    lo,hi,h,*_=block
    x,far=(lo[0],hi[0]) if lo[0]>0 else (hi[0],lo[0])
    return np.array([x,far,lo[1],hi[1],h-1.,.24*(hi[1]-lo[1])],np.float32)


def labels(scene,bodies):
    actual={b['id']:b for b in scene['bodies']}
    body,roof=[],[]
    for b in bodies:
        a=actual[b['id']]
        diff=np.r_[local(a['T'][:3,3],b['T'])[:2],np.subtract(a['size'],b['size']),
                   np.subtract(a['cabin'],b['cabin']),a['color']-b['color'],a['glass']-[20,30,39]]
        body.append(np.r_[diff/BODY_SCALE,SHAPES.index(a['shape']),b['size'],b['T'][:2,0],b['T'][:2,3]])
    for block in scene['blocks']:
        lo,hi,*_=block
        r=next((r for r in scene['roofs'] if lo[0]-.75<r['x']<hi[0]+.75 and
                lo[1]<(r['lo']+r['hi'])/2<hi[1]),None)
        if r is None:
            roof.append(np.zeros(8))
        else:
            p=[r[k] for k in ('x','far','lo','hi','eave','rise')]
            roof.append(np.r_[(p-roof_base(block))/ROOF_SCALE,1.,float(r['shed'])])
    return np.array(body,'f').reshape(-1,21),np.array(roof,'f').reshape(-1,8)


def cache():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    for split,name,t in plan():
        if split=='test':
            continue
        folder=OUT/'features'/split
        folder.mkdir(exist_ok=True,parents=True)
        file=folder/f'{name}-f{t}.npz'
        if file.exists():
            continue
        scene=load(OUT/'teacher_scene'/split/(file.stem+'.zip'))
        scans=unpack(scene)
        road=road_features(scans,scene['poses'])
        bodies,bx,rx=objects(scans,scene['blocks'])
        by,ry=labels(scene,bodies)
        g=scene['ground']
        np.savez(file,bx=bx,rx=rx,by=by,ry=ry,road=road,gt=np.dstack((
            g['rgb'],(g['frame_plus_one']>0).astype('uint8')*255,g['lane']*255)))
        print(file.stem,len(by),len(ry),ry[:,6].sum(),flush=True)


if __name__=='__main__':
    cache()
