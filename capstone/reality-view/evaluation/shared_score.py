"""Score physical, ego-free views only. Never optimise on these records."""
from concurrent.futures import ThreadPoolExecutor
from shared_eval import verify, dump, OUT, TEST, TIMES, LIGHTS, ANGLES, digest, LOCK
from shared_data import replay
from gap_audit import target,read
import json,cv2,numpy as np

def sheet(path,pairs):
    bands=[]
    for a,b in pairs:
        row=[]
        for title,p in (a,b):
            img=read(p)
            assert img.shape==(360,640,3)
            bar=np.full((32,640,3),[21,29,42],np.uint8)
            cv2.putText(bar,title,(12,22),cv2.FONT_HERSHEY_SIMPLEX,.52,(228,237,250),1,cv2.LINE_AA)
            row.append(np.vstack([bar,img]))
        bands.append(np.hstack(row))
    assert cv2.imwrite(str(path),np.vstack(bands)[:,:,::-1])

def score():
    dirs,lock=verify()
    jobs=[(i,l,a) for i in TEST for l in LIGHTS for a in ANGLES]
    with ThreadPoolExecutor(max_workers=2) as pool:
        refs=dict(zip(jobs,pool.map(lambda a: replay(dirs[a[0]],*a[1:]),jobs)))
    categories=dict(full=range(9),car=[2],motorcycle=[3],pedestrian=[4,6],buildings=[7],ground=[1])
    rows=[]
    gallery=['<!doctype html><meta charset="utf-8"><title>RV 640×360</title>',
        '<style>body{font:16px system-ui;background:#132033;color:white;margin:auto;max-width:1280px}img{width:50%;vertical-align:top}a{color:skyblue}</style>',
        '<h1>FusionNet + RV · 未见录像</h1><p>左侧为 RV 原始输出，右侧为仿真真值。两侧均隐藏自车。每张 640×360。</p>']
    examples={}
    for r in lock['rows']:
        i,l,a,t=r['seed'],r['light'],r['yaw'],r['t']
        folder=refs[i,l,a]
        gt,kind,_=target(folder,f'{t:05d}')
        assert gt.shape==(360,640,3) and kind.max()<=8
        pred,zero=[read(OUT/r['files'][k][0]) for k in ('raw','zero')]
        errs=[np.abs(im.astype(np.float32)-gt).mean(2)/255 for im in [pred,zero]]
        metrics={}
        for k,ids in categories.items():
            mask=np.isin(kind,ids)
            metrics[k]=[int(mask.sum()),*[float(e[mask].sum(dtype=np.float64)) for e in errs]]
        truth=folder/f'truth-{t:05d}.png'
        paths=[r['files']['raw'][0],truth.relative_to(OUT).as_posix()]
        rows.append(dict(seed=i,light=l,t=t,yaw=a,metrics=metrics,paths=paths,truth=digest(truth)))
        title=f'{i} / {l} / f{t} / {a:+d} deg'
        gallery.append(f'<h3>{title} &nbsp; L1 {errs[0].mean():.4f}</h3>'+''.join(
            f'<a href="{p}"><img loading="lazy" src="{p}"></a>' for p in paths))
        if t==TIMES[0] and a==ANGLES[TEST.index(i)]:
            examples[i,l]=(('RV  /  '+title,OUT/paths[0]),('Simulator reference  /  '+title,truth))
    summary={}
    for light in (*LIGHTS,'all'):
        group=[r for r in rows if r['light']==light or light=='all']
        summary[light]={}
        for k in categories:
            n,e,b=np.sum([r['metrics'][k] for r in group],axis=0)
            summary[light][k]=dict(pixels=int(n),l1=e/n if n else None,zero=b/n if n else None)
    for i in TEST:
        sheet(OUT/f'pair-{i}.png',[examples[i,l] for l in LIGHTS])
    (OUT/'index.html').write_text('\n'.join(gallery),encoding='utf-8')
    timings={k:np.percentile([r[k] for r in lock[part]],[50,95]).tolist()
            for k,part in [('encode_ms','times'),('query_ms','rows')]}
    dump(OUT/'score.json',dict(frozen=digest(LOCK),timings=timings,summary=summary,rows=rows))
    print(summary,timings)

if __name__=='__main__': score()
