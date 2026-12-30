"""Evaluation only. Compare the fixed screenshot region and all audited views."""
import json
import numpy as np
from geometry640_sensors import WORK
from geometry640_score import read

# Rectangle around the user's marked streetlight, on the original 640x360 grid.
ROI = (550, 45, 630, 265)
CASE = 'tr-10207-city-f25-yaw-45'


def evaluate(work=WORK):
    records=json.loads((work/'detail/metrics.json').read_text())['records']
    rows=[]
    for r in records:
        key=r['path']
        d=work/'reference'/r['clip']/str(r['yaw'])
        gt=read(d/("truth-"+r['frame']+".png")).astype(float)
        cm=read(d/("depth-"+r['frame']+".png"))
        depth=cm[:,:,0]*2.56+cm[:,:,1]*.01
        row={'case':key}
        for variant in ('detail','poles'):
            folder=work/variant/key
            pixels=read(folder/'reconstructed.png')
            error=abs(gt-pixels).mean(2)/255
            with np.load(folder/'reconstructed.npz') as data:
                z=data['depth']
                hit=abs(z-depth)<=.10+.02*depth
            metrics=dict(l1=float(error.mean()),depth=float(hit[(depth>.25)&(depth<100)].mean()))
            if key==CASE:
                x,y,rgt,bot=ROI
                sl=np.s_[y:bot,x:rgt]
                metrics.update(roi_l1=error[sl].mean(),roi_depth=hit[sl].mean(),
                               roi_near_depth=hit[sl][depth[sl]<20].mean())
            row[variant]=metrics
        rows.append(row)
    assert len({r['case'] for r in rows})==len(rows)==21
    summary={v:np.mean([r[v]['l1'] for r in rows]) for v in ('detail','poles')}
    summary.update(roi=ROI, example=next(r for r in rows if r['case']==CASE),
                   wins=sum(r['poles']['l1']<r['detail']['l1'] for r in rows),
                   losses=sum(r['poles']['l1']>r['detail']['l1'] for r in rows))
    print(json.dumps(summary,indent=2))
    (work/'poles/metrics.json').write_text(json.dumps(dict(**summary,records=rows),indent=2))


if __name__=='__main__':
    evaluate()
