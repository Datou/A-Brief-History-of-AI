"""Matched raw views and building-hidden diagnostics. All references are scoring-only."""
import numpy as np
from stream_eval import locked,OUT,ROOT,dump,digest,IDS
from gap_audit import read
from shared_score import sheet

def summarize(rows):
    result={}
    for k in rows[0]['metrics']:
        count,a,b=np.sum([r['metrics'][k] for r in rows],0)
        result[k]=dict(pixels=int(count),before=a/count if count else None,after=b/count if count else None,
                        reduction=1-b/a if a else None,
                        improved=sum(r['metrics'][k][1]>r['metrics'][k][2] for r in rows),
                        worse=sum(r['metrics'][k][1]<r['metrics'][k][2] for r in rows))
    return result

def score():
    rows=locked()
    for r in rows:
        i,t,a=r['name'],r['t'],r['yaw']
        stem=f'{i}-{t}-{a}'
        ref=ROOT/i/str(a)
        hidden=ROOT/'layers/reveal'
        truth=ref/f'truth-with-ego-{t:05d}.png'
        reveal=hidden/f'{stem}-rgb.png'
        k=read(ref/f'classes-{t:05d}.png')[:,:,0]
        k2=read(hidden/f'{stem}-label.png')[:,:,0]
        check=read(hidden/f'{stem}-check.png')[:,:,0]
        diff=int((np.where(np.isin(k,[2,3,4,5]),k,0)!=check).sum())
        if diff>10: raise ValueError((stem,diff))
        r['alignment']=diff
        gt=read(truth).astype(float)
        gt2=read(reveal).astype(float)
        images=[read(OUT/r['files'][key][0]) for key in ('old','new','old-cut','new-cut')]
        errs=[np.abs(im-g).mean(2)/255 for im,g in zip(images,[gt,gt,gt2,gt2])]
        metrics={}
        for label,code in [('vehicle',2),('motorcycle',3),('person',4),('ground',1),('building',7),('all',None)]:
            mask=(k==code) if code else np.ones_like(k,bool)
            metrics[label]=[int(mask.sum()),*[float(e[mask].sum()) for e in errs[:2]]]
            if code in [2,3,4]:
                roi=(k==7)&(k2==code)&(check==0)
                metrics['behind_'+label]=[int(roi.sum()),*[float(e[roi].sum()) for e in errs[2:]]]
        r['metrics']=metrics
        r['truth']=truth.relative_to(ROOT).as_posix()
        r['revealed']=reveal.relative_to(ROOT).as_posix()
    report=dict(frozen=digest(ROOT/'layers/lock.json'),summary=summarize(rows),by_seed={
        str(i):summarize([r for r in rows if r['name']==str(i)]) for i in IDS},rows=rows)
    dump(ROOT/'scores.json',report)
    for k,v in report['summary'].items(): print(k,v)
    return rows

if __name__=='__main__':score()
