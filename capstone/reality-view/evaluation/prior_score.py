"""Offline scoring on the entire fixed orbit grid, after hashing predictions."""
import hashlib
import json
from pathlib import Path
from collections import Counter
import cv2
import numpy as np
from geometry640_score import counts,read
from geometry640_detail_score import summary
from geometry640_sensors import orbit_camera
from prior_infer import VARIANTS,result
from prior_split import BASE,TEST,FRAMES,YAWS


def main():
    hashes=json.loads((BASE/'predictions.json').read_text())
    for path,digest in hashes.items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,path
    ref=BASE/'reference'
    checks=json.loads((ref/'visibility.json').read_text())
    expected={(n,t,y) for n in TEST for t in FRAMES for y in YAWS}
    assert len(checks)==len(expected) and expected=={
        (r['clip'],int(r['frame']),r['yaw']) for r in checks}
    rows=[]
    sums={g:{k:Counter() for k in VARIANTS} for g in (*TEST,'clear','all','cap_visible')}
    mismatches=[]
    frames={}
    for r in checks:
        name,stem,yaw=r['clip'],r['frame'],r['yaw']
        d=ref/name/str(yaw)
        if yaw==0:
            for cam in range(6):
                a=cv2.imread(str(d/f'source-{stem}-c{cam}.jpg'))
                b=cv2.imread(str(BASE/'logs'/name/'images'/f'{stem}_c{cam}.jpg'))
                mismatches.append(float(cv2.absdiff(a,b).mean()/255))
        ok=bool(r['clear'] and r['full'] and r['occluded']<=.01)
        folder=result(name,int(stem),yaw)
        info=json.loads((folder/'geometry.json').read_text())
        assert max(info['frames'])==int(stem)
        frames[name,stem]=Counter({k:info[k] for k in ('cars','total','learned_blocks','blocks')})
        target=read(d/f'truth-{stem}.png')
        mask=read(d/f'visible-{stem}.png')[:,:,0]
        z=read(d/f'depth-{stem}.png')
        depth=z[:,:,0]*2.56+z[:,:,1]*.01
        P,K,_=orbit_camera(yaw)
        y,x=np.mgrid[:360,:640]
        high=(mask==7)&(P[2,3]+depth*(P[2,2]+P[2,1]*(y+.5-180)/K[1,1]+P[2,0]*(x+.5-320)/K[0,0])>4.5)
        groups=['all']
        if ok:
            groups.extend(['clear',name])
            if info['pixels'][1]:
                groups.append('cap_visible')
        metrics={}
        for label in VARIANTS:
            img=read(folder/(label+'.png'))
            with np.load(folder/(label+'.npz')) as data:
                pred=dict(data)
            c=counts(img,target,mask,depth,pred)
            hit=abs(pred['depth']-depth)<=.1+.02*depth
            c.update(high=int(high.sum()),high_err=float(abs(img[high].astype(float)-target[high]).sum()/(255*3)),
                     high_hit=int((hit&high).sum()))
            for g in groups:
                sums[g][label].update(c)
            metrics[label]=summary(c)
        rows.append(dict(**r,accepted=ok,path=folder.name,metrics=metrics,pixels=info['pixels'],
                         truth=f'reference/{name}/{yaw}/truth-{stem}.png'))
    accepted=[r for r in rows if r['accepted']]
    out=dict(n=len(accepted),queries=len(rows),source_count=len(mismatches),
             source_mean=float(np.mean(mismatches)),source_max=max(mismatches),
             frames=sum(frames.values(),Counter()),visible=[sum(r['pixels'][i]>0 for r in accepted) for i in range(3)],
             pixels=np.sum([r['pixels'] for r in accepted],0).tolist(),
             summary={g:{k:summary(c) for k,c in agg.items()} for g,agg in sums.items()},
             records=rows)
    (BASE/'metrics.json').write_text(json.dumps(out,indent=2))
    print({k:v for k,v in out.items() if k not in ['records','summary']})
    print(json.dumps(out['summary']['clear'],indent=2))


if __name__=='__main__':
    main()
