"""Measure pixels behind buildings, separately from physically visible actors."""
from shared_layer_test import FOLDER, CATEGORIES, signature, verify, digest, OUT, HERE, dump, read, sheet
import json
import numpy as np

def main():
    verify()
    lock=json.loads((FOLDER/'lock.json').read_text())
    assert lock['signature']==signature()
    rows=lock['rows']
    assert len(rows)==96 and len(set((r['name'],r['t'],r['yaw']) for r in rows))==96
    for r in rows:
        t,a,n=r['t'],r['yaw'],r['name']
        assert digest(OUT/r['src'])==r['src_sha'] and digest(OUT/r['path'])==r['sha']
        b,img=read(OUT/r['src']),read(OUT/r['path'])
        folder=OUT/n/str(a)
        normal=read(folder/f'classes-{t:05}.png')[:,:,0]
        stem=FOLDER/'reveal'/f'{n}-{t}-{a}'
        check=read(str(stem)+'-check.png')[:,:,0]
        err=int((np.where(np.isin(normal,[2,3,4,5]),normal,0)!=check).sum())
        if err>10: raise RuntimeError(f'Misaligned replay {stem}, {err} pixels')
        r['mask_difference']=err
        rgb=read(str(stem)+'-rgb.png').astype(float)
        labels=read(str(stem)+'-label.png')[:,:,0]
        before=np.abs(b-rgb).mean(2)/255
        after=np.abs(img-rgb).mean(2)/255
        for key,code in CATEGORIES.items():
            region=(normal==7)&(labels==code)&(check==0)
            r[key]=[int(region.sum()),float(before[region].sum()),float(after[region].sum()),
                    int(((img!=b).any(2)&region).sum())]
        if n=='ped-holdout' and t==55 and a in (79,124):
            sheet(FOLDER/f'holdout-{a}.png',[
                (('RV / cutaway off',OUT/r['src']),('Simulator / physical view',folder/f'truth-with-ego-{t:05}.png')),
                (('RV / layered cutaway',OUT/r['path']),('Simulator / buildings hidden',str(stem)+'-rgb.png'))])
    summary={}
    for holdout in (False,True):
        subset=[r for r in rows if (r['name']=='ped-holdout')==holdout]
        scores={}
        for group in CATEGORIES:
            count,b,a,mod=np.sum([r[group] for r in subset],axis=0)
            scores[group]=dict(pixels=int(count),before=b/count if count else None,after=a/count if count else None,changed=int(mod),
                views_better=sum(r[group][2]<r[group][1] for r in subset),
                views_worse=sum(r[group][2]>r[group][1] for r in subset))
        summary['holdout' if holdout else 'development']=scores
    print(summary)
    dump(FOLDER/'reveal.json',dict(summary=summary,rows=rows,probe=digest(HERE/'shared_reveal.mjs')))
    (FOLDER/'index.html').write_text((HERE/'shared_viewer.html').read_text(encoding='utf-8'),encoding='utf-8')

if __name__=='__main__': main()
