"""Replay the exact original sensor packets and compare against the saved views."""
from aisle_run import *
from aisle_view import parking_view

@torch.inference_mode()
def replay(d,output):
    enc,net=StreamEncoder(),decoder()
    p=Aisle()
    output.mkdir(exist_ok=True,parents=True)
    clip=Clip(d)
    records=json.loads((d/'records.json').read_text())
    for t in range(4,clip.n):
        state=enc.encode(clip,t,'day')
        # Isolate the display change. Keep the original sensor-derived
        # target from the first stage frame despite later detector fixes.
        detected=records[t-4]['detected']
        if detected and not p.bay:
            p.bay=detected
            p.sign=detected['side']
        phase,cmd,path=p.step(state,clip.idx['frames'][t])
        assert records[t-4]['controls']==cmd
        raw,hud=parking_view(state,net,auto_camera(p,t),p,path)
        for k,v in [('rv',raw),('hud',hud)]:save(output/f'{t:03d}-{k}.png',v)
        if t%10==0:print(t,list(p.rows.rows),[len(m.memory) for m in p.rows.models.values()],flush=True)
    from shared_score import sheet
    from gap_audit import read
    stats=[]
    for gt in sorted(d.glob('*-rgb.png')):
        stem=gt.name[:3]
        img=read(gt).astype(float)
        mask=read(d/f'{stem}-mask.png')[:,:,0]==1
        images=[read(root/f'{stem}-rv.png') for root in [d,output]]
        error=[np.abs(a-img).mean(2)/255 for a in images]
        stats.append(dict(frame=int(stem),full=[e.mean() for e in error],pixels=int(mask.sum()),
                          car=[e[mask].sum() for e in error]))
        sheet(output/f'{stem}-compare.png',[(('Previous display',d/f'{stem}-hud.png'),('New display',output/f'{stem}-hud.png')),
                (('New RV / no ego',output/f'{stem}-rv.png'),('Simulator / no ego',gt))])
    metrics=dict(frames=stats,full=np.mean([r['full'] for r in stats],0).tolist(),
            car=(np.sum([r['car'] for r in stats],0)/sum(r['pixels'] for r in stats)).tolist())
    dump(output/'metrics.json',metrics)
    print(metrics['full'],metrics['car'])

if __name__=='__main__':replay(BASE/'dev1/right',BASE/'replay')

