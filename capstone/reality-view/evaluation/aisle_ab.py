"""Ablate the contact pass without changing controls or camera poses."""
from pathlib import Path
import numpy as np
import cv2,torch,sys
from aisle_run import BASE,Clip,Aisle,StreamEncoder,decoder,auto_camera,save,dump
from aisle_contact import contact_view
from parking_report import load,sheet,read

@torch.inference_mode()
def compare(d,old,src,output,net):
    output.mkdir(exist_ok=True,parents=True)
    enc,p=StreamEncoder(),Aisle()
    clip=Clip(d)
    records=load(d/'records.json')
    samples=[]
    for t in range(4,clip.n):
        s=enc.encode(clip,t,'day')
        r=records[t-4]
        if r['detected'] and not p.bay:
            p.bay=r['detected']
            p.sign=p.bay['side']
        phase,cmd,path=p.step(s,clip.idx['frames'][t])
        assert cmd==r['controls'] and phase==r['phase']
        camera=auto_camera(p,t)
        raw,hud=contact_view(s,net,camera,p,path)
        stem=f'{t:03d}'
        for k,v in [('rv',raw),('hud',hud)]:save(output/f'{stem}-{k}.png',v)
        if not (d/f'{stem}-prediction.json').exists():continue
        gt=d/f'{stem}-rgb.png'
        ref=read(gt).astype(float)
        mask=read(d/f'{stem}-mask.png')[:,:,0]==1
        first=d/f'{stem}-{old}.png'
        second=src/f'{stem}-rv.png'
        final=output/f'{stem}-rv.png'
        err=[np.abs(read(f)-ref).mean(2)/255 for f in [first,second,final]]
        edge=cv2.morphologyEx(mask.astype('uint8'),cv2.MORPH_GRADIENT,np.ones((5,5),np.uint8))>0
        samples.append(dict(t=t,regions={k:[int(m.sum()),*[e[m].sum() for e in err]] for k,m in
                     [('frame',mask|~mask),('vehicle',mask),('edge',edge)]}))
        sheet(output/f'{stem}-compare.png',[(('Previous display',d/f'{stem}-hud.png'),('Refined display',output/f'{stem}-hud.png')),
                        (('Refined RV / no ego',final),('Simulator / no ego',gt))])
    metrics={}
    for k in samples[0]['regions']:
        totals=np.sum([r['regions'][k] for r in samples],0)
        metrics[k]=(totals[1:]/totals[0]).tolist()
    dump(output/'metrics.json',dict(samples=samples,metrics=metrics))
    print(d,metrics,flush=True)

if __name__=='__main__':
    net=decoder()
    compare(BASE/'dev1/right','rv',BASE/'replay',BASE/'contact',net)
    if '--recheck' in sys.argv:
        for k in ['left','right','full']:
            d=BASE/'holdout2'/k
            compare(d,'before',d,BASE/'recheck'/k,net)

