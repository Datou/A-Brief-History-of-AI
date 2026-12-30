"""Paired metrics by visibility, road, semantic category, and changed pixels."""
import argparse
import hashlib
from collections import Counter,defaultdict
import json
from pathlib import Path
import cv2
import numpy as np
from geometry640_score import counts,scores
from geometry640_sensors import orbit_camera
from gap_audit import ROOT,DEV,NAMES,target,read
from prior_split import TEST,FRAMES,YAWS

LABELS=['vehicle','filled','repair']


def groups(k):
    return {'building':k==7,'vehicle':np.isin(k,[2,3]),'sky':k==8,'ground':k==1,
            'other':~np.isin(k,[1,2,3,7,8])}


def summarize(c):
    d=scores(c)
    for name in ['mask','high','core','boundary']:
        if c[name]:
            d[name+'_rgb']=c[name+'_err']/c[name]
            d[name+'_hit']=c[name+'_ok']/c[name]
    d.update(filled_pixels=c['mask'],building_overlap=c['overlap'],miss_as_sky=c['sky_miss'],
             area=c['pixels'],grad=c['grad_err']/c['pixels'],worst_patch=c['peak']/c['views'],
             fixed_patch=c['fixed']/c['views'])
    d['share']={k:round(100*c['region_'+k]/c['l1'],3) for k in groups(np.zeros(1))}
    return d


def score(dev,hold=False):
    root=DEV if dev else ROOT
    if hold:
        from gap_holdout import HOLD,TIMES,seal
        seal()
        helper=Path(__file__).with_name('gap_hold_prepare.py')
        assert (ROOT/'hold_detector.sha256').read_text()==hashlib.sha256(helper.read_bytes()).hexdigest()
    elif not dev:
        from gap_reference import freeze
        freeze()
        for p,digest in json.loads((ROOT/'extra.json').read_text()).items():
            assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==digest
    labels=LABELS+['upper'] if hold else (LABELS if dev else LABELS+['fallback','upper'])
    vis=json.loads((root/'reference'/('hold_visibility.json' if hold else 'visibility.json')).read_text())
    expected={(n,t,y) for n in (HOLD if hold else TEST if dev else NAMES)
              for t in (TIMES if hold else FRAMES) for y in YAWS}
    assert len(vis)==len(expected) and expected=={(row['clip'],int(row['frame']),row['yaw']) for row in vis}
    rows=[]
    stats=defaultdict(lambda:{k:Counter() for k in labels})
    source=[]
    for row in vis:
        n,s,yaw=row['clip'],row['frame'],row['yaw']
        key=f'{n}-f{int(s)}-yaw{yaw}'
        out=ROOT/'results'/key
        folder=root/'reference'/n/str(yaw)
        gt,k,z=target(folder,s)
        if yaw==0:
            for j in range(6):
                a=read(folder/f'source-{s}-c{j}.jpg')
                b=read(root/'logs'/n/'images'/f'{s}_c{j}.jpg')
                source.append(float(cv2.absdiff(a,b).mean()/255))
        mask=read(out/'mask.png')[:,:,0]>0
        base=root/'results'/key
        before=read(base/'vehicle.png')
        good=(cv2.absdiff(before,gt).mean(2)<.03*255)
        with np.load(base/'vehicle.npz') as data:
            owners=data['owner']
        fixed=np.isin(owners,[2,3,9])
        accepted=bool(row['clear'] and row['full'] and row['occluded']<=.01)
        metrics={}
        heat=cv2.absdiff(before,gt).mean(2)/255
        _,_,_,(px,py)=cv2.minMaxLoc(cv2.blur(heat,(96,96))[48:313,48:593])
        P,K,_=orbit_camera(yaw)
        high=(k==7)&(P[2,3]+z*(P[2,2]+P[2,1]*(np.arange(360)[:,None]+.5-180)/K[1,1])>4.5)
        boundary=cv2.morphologyEx(k,cv2.MORPH_GRADIENT,np.ones((5,5),np.uint8))>0
        for label in labels:
            path=base if label=='vehicle' else out
            img=read(path/(label+'.png'))
            assert np.array_equal(img[fixed],before[fixed]),key
            with np.load(path/(('filled' if label=='repair' else label)+'.npz')) as data:
                pred=dict(data)
            c=counts(img,gt,k,z,pred)
            err=cv2.absdiff(img,gt).mean(2)/255
            hit=abs(pred['depth']-z)<=.10+.02*z
            for tag,area in [('mask',mask),('high',high),('core',good),('boundary',boundary)]:
                c[tag]=int(area.sum())
                c[tag+'_err']=float(err[area].sum())
                c[tag+'_ok']=int(hit[area].sum())
            for tag,area in groups(k).items():
                c['region_'+tag]=float(err[area].sum())
            c['sky_miss']=int(((pred['owner']==0)&(k==7)).sum())
            c['overlap']=int(((k==7)&mask).sum())
            c['peak']=float(cv2.blur(err,(96,96))[48:313,48:593].max())
            c['fixed']=float(err[py:py+96,px:px+96].mean())
            c['views']=1
            residual=img.astype(np.float32)-gt
            c['grad_err']=float(sum(abs(np.diff(residual,axis=i)).mean() for i in (0,1))*k.size/510)
            metrics[label]=summarize(c)
            for g in (['all','clear',n] if accepted else ['all']):
                stats[g][label].update(c)
        rows.append(dict(**row,accepted=accepted,path=key,roi=[px,py,96,96],
                         truth=str(folder/f'truth-{s}.png'),base=str(base),metrics=metrics))
    agg={g:{l:summarize(c) for l,c in d.items()} for g,d in stats.items()}
    ok=[r for r in rows if r['accepted']]
    wins={}
    for a,b in list(zip(labels,labels[1:]))+[('vehicle',l) for l in labels[2:]]+([] if dev else [('repair','upper')]):
        diff=np.array([r['metrics'][b]['rgb']-r['metrics'][a]['rgb'] for r in ok])
        wins[a+'_'+b]=[int((diff<0).sum()),int((diff==0).sum()),int((diff>0).sum())]
    report=dict(accepted=len(ok),total=len(rows),source_mean=float(np.mean(source)),
                source_max=float(max(source)),wins=wins,summary=agg,records=rows)
    (ROOT/('hold_metrics.json' if hold else 'dev_metrics.json' if dev else 'metrics.json')).write_text(json.dumps(report,indent=2))
    print(len(ok),len(rows),np.mean(source),wins)
    for g,t in agg.items():
        for l,s in t.items():
            print(g,l,*[round(s.get(k) or 0,5) for k in ['rgb','building_rgb','building_depth','high_hit','core_rgb','grad','worst_patch','mask_rgb','filled_pixels','building_overlap','miss_as_sky']])
    print(agg['clear']['repair']['share'])


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--dev',action='store_true')
    ap.add_argument('--hold',action='store_true')
    args=ap.parse_args()
    score(args.dev,args.hold)
