"""Partition RGB error by true surface, predicted source and depth ordering."""
from collections import Counter
from pathlib import Path
import json
import cv2
import numpy as np

EXP=Path.home()/'.codex/data/reality-geometry640-20261227'
ROOT=EXP/'gaps'
DEV=EXP/'prior'
NAMES=tuple(f'gap-{291001+i}-'+('town' if i%2 else 'city') for i in range(4))


def read(p):
    return cv2.imread(str(p))[:,:,::-1].copy()


def target(d,s):
    z=read(d/f'depth-{s}.png')
    return read(d/f'truth-{s}.png'),read(d/f'visible-{s}.png')[:,:,0],z[:,:,0]*2.56+z[:,:,1]*.01


def audit(pred,d,s,label):
    img=read(pred/(label+'.png'))
    gt,k,z=target(d,s)
    with np.load(pred/(label+'.npz')) as data:
        owner,depth=data['owner'],data['depth']
    err=np.abs(img.astype(np.float32)-gt).mean(2)/255
    obs=np.where(owner==7,3,np.where(owner==8,4,np.minimum(owner,2)))
    order=np.where(abs(depth-z)<.1+.02*z,0,np.where(depth<z,1,2))
    order[k==8]=np.where(owner[k==8]==0,0,1)
    code=k.astype(int)*100+10*obs+order
    return np.bincount(code.ravel(),weights=err.ravel(),minlength=900),np.bincount(code.ravel(),minlength=900),err


if __name__=='__main__':
    rows=json.loads((DEV/'metrics.json').read_text())['records']
    for label in ('vehicle','learned'):
        allerr=np.zeros(900)
        counts=np.zeros(900)
        worst=[]
        for r in rows:
            if not r['accepted']:
                continue
            a,c,e=audit(DEV/'results'/r['path'],(DEV/r['truth']).parent,r['frame'],label)
            allerr+=a
            counts+=c
            _,value,_,xy=cv2.minMaxLoc(cv2.blur(e,(96,96)))
            worst.append((round(value,3),r['path'],xy))
        frac=100*allerr/allerr.sum()
        print(label,'by class',np.round(frac.reshape(-1,100).sum(1),1))
        print('code, share, mean, pixels')
        for i in np.argsort(-frac)[:16]:
            print(i,round(frac[i],2),round(allerr[i]/counts[i],3),int(counts[i]))
        print(sorted(worst,reverse=True)[:6])
