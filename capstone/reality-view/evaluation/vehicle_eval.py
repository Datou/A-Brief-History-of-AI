"""Replay archived control logs. All predictions finish before reading reference images."""
import argparse
from pathlib import Path
import cv2
import numpy as np
from shared_model import Clip, OUT, torch, orbit_camera
from shared_live import decoder
from shared_stream import StreamEncoder
from shared_eval import dump, save
from parking_report import read, load, sheet
from vehicle_display import Scene, DriveView
from vehicle_packets import packet
from aisle_policy import Aisle
from aisle_view import auto_camera

SUITES={'loop':('restart','stop','yield'),'aisle':('right','left','full')}

@torch.inference_mode()
def replay(src,dst,enc,net,parking,export):
    dst.mkdir(exist_ok=True,parents=True)
    clip=Clip(src)
    scene=Scene()
    policy=Aisle()
    records=load(src/'records.json') if parking else []
    rows,stems,clouds,can=[],[],[],[]
    for t in range(4,clip.n):
        f=clip.idx['frames'][t]
        state=enc.encode(clip,t,'day')
        scene.update(state,f)
        rows.append(dict(frame=t,tracks=scene.tracks))
        if export:
            clouds.append(packet(state).astype('float32'))
            can.append([f['t'],f['can']['speed'],f['can']['yawRate']])
        if parking:
            phase,cmd,path=policy.step(state,f)
            assert cmd==records[t-4]['controls'] and phase==records[t-4]['phase']
            # Accumulate road paint even between scored frames.
            raw,_=scene.parking(state,net,auto_camera(policy,t),policy,path,phase)
            stem=f'{t:03d}'
            if (src/f'{stem}-prediction.json').exists():
                save(dst/f'{stem}-rv.png',raw)
                stems.append(stem)
        elif (src/f'{t}-predicted.json').exists():
            drive=DriveView(state,net)
            for yaw in (-26,6,23):
                stem=f'{t}-{yaw}'
                raw=scene.draw(drive.reconstruct(yaw,cut=False),orbit_camera(yaw))[0]
                save(dst/f'{stem}-rv.png',raw)
                stems.append(stem)
    if export:
        np.savez_compressed(dst/'packets.npz',can=can,offsets=np.cumsum([0]+list(map(len,clouds))),
                            points=np.concatenate(clouds))
    dump(dst/'tracks.json',rows)
    dump(dst/'views.json',stems)
    print(src.name,len(rows),len(stems),flush=True)

def score(src,dst):
    rows=[]
    for stem in load(dst/'views.json'):
        pred=dst/f'{stem}-rv.png'
        ref=src/f'{stem}-rgb.png'
        label=read(src/f'{stem}-mask.png')[:,:,0]
        gt=read(ref).astype(np.float32)
        car=(label==1).astype('uint8')
        masks=dict(full=np.ones_like(car,bool),vehicle=car>0,
                   contour=cv2.morphologyEx(car,cv2.MORPH_GRADIENT,np.ones((5,5),np.uint8))>0)
        errors=[abs(read(p)-gt).mean(2)/255 for p in (src/f'{stem}-rv.png',pred)]
        rows.append(dict(view=stem,**{k:[int(m.sum()),*[float(e[m].sum()) for e in errors]] for k,m in masks.items()}))
        sheet(dst/f'{stem}-compare.png',[((f'Common RV   /   {src.name}   {stem}',pred),('Reference',ref))])
    assert rows and len(rows)==len(list(src.glob('*-mask.png')))
    dump(dst/'metrics.json',rows)
    return rows

def summary(rows):
    out={'views':len(rows)}
    for k in ('full','vehicle','contour'):
        n,a,b=np.sum([r[k] for r in rows],0)
        out[k]=dict(pixels=int(n),specialist=a/n,common=b/n) if n else None
    return out

def main(root,export):
    enc,net=StreamEncoder(),decoder()
    for kind,tasks in SUITES.items():
        for task in tasks:
            replay(OUT/kind/'holdout3'/task,root/task,enc,net,kind=='aisle',export and task in ('restart','right'))
    scores={}
    for kind,tasks in SUITES.items():
        cases=[]
        for task in tasks:
            rows=score(OUT/kind/'holdout3'/task,root/task)
            scores[task]=summary(rows)
            cases.extend(rows)
        scores[kind]=summary(cases)
        print(kind,scores[kind],flush=True)
    dump(root/'metrics.json',scores)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--name',default='vehicles')
    ap.add_argument('--export',action='store_true')
    a=ap.parse_args()
    main(OUT/a.name,a.export)

