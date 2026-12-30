"""Isolated comparison of three refinement stages with the prior 640 renderer."""
import json
from collections import Counter
import numpy as np
from geometry640_score import counts, scores, read
from geometry640_sensors import WORK, CASES, orbit_camera

VARIANTS=('previous','shape','untextured','reconstructed')


def summary(c):
    d=scores(c)
    if c['high']:
        d.update(high_rgb=c['high_err']/c['high'], high_depth=c['high_hit']/c['high'])
    return d


def main(work=WORK):
    ref=work/'reference'
    checks=json.loads((ref/'visibility.json').read_text())
    assert {(r['clip'],int(r['frame']),r['yaw']) for r in checks} == {
        (name,t,yaw) for name,frames in CASES.items() for t in frames for yaw in (0,-45,120)}
    agg={v:Counter() for v in VARIANTS}
    rows=[]
    for row in checks:
        if not row['clear'] or not row['full'] or row['occluded']>.01:
            continue
        name,stem,yaw=row['clip'],row['frame'],row['yaw']
        key=f'{name}-f{int(stem)}-yaw{yaw}'
        folder=work/'detail'/key
        d=ref/name/str(yaw)
        target=read(d/f'truth-{stem}.png')
        kind=read(d/f'visible-{stem}.png')[:,:,0]
        packed=read(d/f'depth-{stem}.png')
        depth=packed[:,:,0]*2.56+packed[:,:,1]*.01
        T,K,_=orbit_camera(yaw)
        y,x=np.mgrid[:360,:640]
        height=T[2,3]+depth*(T[2,2]+T[2,1]*(y+.5-180)/K[1,1]+T[2,0]*(x+.5-320)/K[0,0])
        high=(kind==7)&(height>4.5)
        info=json.loads((folder/'geometry.json').read_text())
        metrics={}
        for label in VARIANTS:
            base=work/'results'/key/'reconstructed' if label=='previous' else folder/label
            img=read(base.with_suffix('.png'))
            with np.load(base.with_suffix('.npz')) as data:
                pred=dict(data)
            c=counts(img,target,kind,depth,pred)
            hit=abs(pred['depth']-depth)<=.1+.02*depth
            c.update(high=int(high.sum()),high_err=float(abs(img[high].astype(float)-target[high]).sum()/(255*3)),
                     high_hit=int((hit&high).sum()))
            agg[label].update(c)
            metrics[label]=summary(c)
        rows.append(dict(**row,path=key,inside=info['interior'],metrics=metrics,
                         reference=f'../reference/{name}/{yaw}/truth-{stem}.png'))
    assert len(rows)==21 and len(set(r['path'] for r in rows))==21
    result=dict(n=len(rows),summary={v:summary(c) for v,c in agg.items()},
                wins={v:sum(r['metrics'][v]['rgb']<r['metrics']['previous']['rgb'] for r in rows)
                      for v in VARIANTS[1:]})
    print(json.dumps(result,indent=2))
    (work/'detail/metrics.json').write_text(json.dumps(dict(**result,records=rows),indent=2))


if __name__=='__main__':
    main()
