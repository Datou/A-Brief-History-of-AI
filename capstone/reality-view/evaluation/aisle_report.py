"""Compare the two renderers on exactly the same sensor packets and camera path."""
import sys
import cv2
import numpy as np
import torch
from aisle_run import BASE, Clip, Aisle, StreamEncoder, decoder, auto_camera, save, digest, dump
from parking_memory import ParkedSurfaces
from parking_view import parking_view as previous_view
from parking_report import report, load, read, sheet
from shared_data import TRAIN, VAL, TEST

@torch.inference_mode()
def baseline(folder):
    lock=load(folder/'lock.json')
    done=load(folder/'complete.json')
    assert digest(folder/'lock.json')==done['lock']
    previous=folder/'baseline.json'
    if previous.exists():
        for path,sig in load(previous).items():
            assert digest(folder/path)==sig
        return
    hashes={}
    net=decoder()
    for seed,task in lock['jobs']:
        assert seed not in set(TRAIN+VAL+TEST+(531101,537512,537519,537522))
        d=folder/task
        assert digest(d/'records.json')==done['runs'][task]
        records=load(d/'records.json')
        p=Aisle()
        p.surfaces=ParkedSurfaces()
        enc=StreamEncoder()
        clip=Clip(d)
        for t in range(4,clip.n):
            state=enc.encode(clip,t,'day')
            phase,cmd,path=p.step(state,clip.idx['frames'][t])
            r=records[t-4]
            assert phase==r['phase'] and cmd==r['controls'] and p.bay==r['detected']
            if not (d/f'{t:03d}-prediction.json').exists():
                p.surfaces.update(state,p)
                continue
            raw,_=previous_view(state,net,auto_camera(p,t),p,path)
            file=d/f'{t:03d}-before.png'
            hashes[file.relative_to(folder).as_posix()]=save(file,raw)[1]
        print(task,'matched controls',len(records),flush=True)
    dump(previous,hashes)

def score(row,file,gt,mask,error):
    before=np.abs(read(file('before')).astype(float)-gt).mean(2)/255
    vehicle=mask==1
    edge=cv2.morphologyEx(vehicle.astype('uint8'),cv2.MORPH_GRADIENT,np.ones((5,5),np.uint8))>0
    row['regions']={}
    for name,m in [('frame',mask>=0),('vehicle',vehicle),('edge',edge),('background',~vehicle)]:
        row['regions'][name]=[int(m.sum()),before[m].sum(),error[m].sum()]
    sheet(file('compare'),[(('Previous RV',file('before')),('Two-sided RV',file('rv'))),
           (('Simulator / no ego',file('rgb')),(f"Display / {row['phase']} / frame {row['t']}",file('hud')))])

def summary(views):
    groups=dict(views)
    groups['all']=[r for rows in views.values() for r in rows]
    groups['overhead']=[r for r in groups['all'] if r['angle']==90]
    changes={}
    for task,rows in groups.items():
        out={}
        for name in rows[0]['regions']:
            values=np.array([r['regions'][name] for r in rows])
            n,a,b=values.sum(0)
            if not n or not a:continue
            out[name]=dict(pixels=int(n),before=a/n,after=b/n,relative=b/a-1,
                           improved=int((values[:,2]<values[:,1]).sum()),
                           worse=int((values[:,2]>values[:,1]).sum()),samples=len(rows))
        changes[task]=out
        print(task, {k:round(v['relative']*100,2) for k,v in out.items()})
    return changes

if __name__=='__main__':
    root=BASE/sys.argv[1]
    baseline(root)
    report(root,sys.modules[__name__])

