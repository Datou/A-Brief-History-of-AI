"""Render an orbit, compare display options, then score against simulator-only labels."""
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from stream_eval import OUT,ROOT,locked,Clip,StreamEncoder,decoder,directory,dump,digest
from stream_walls import RoadScene,MODES
from shared_score import sheet
from gap_audit import read

WEB=ROOT/'walls'
SAMPLE=OUT/'people/stress-457905-city'

@torch.inference_mode()
def views(scene,angle,folder):
    folder.mkdir(parents=True,exist_ok=True)
    pts=scene.state['points']
    drive=scene.state['drive'].clone()
    assert not ((scene.groups>0)&(scene.protected|((pts[:,6]>=2)&(pts[:,6]<=7)))).any()
    hits={}
    for mode in MODES:
        img=scene.render(angle,mode)[1].cpu().numpy()
        assert img.shape==(360,640,3)
        assert cv2.imwrite(str(folder/f'wall-{mode}.png'),img[:,:,::-1])
        hits[mode]=scene.last_hidden
    assert hits['all']>=hits['road']>=hits['local']==0
    assert torch.equal(drive,scene.state['drive'])
    return hits

@torch.inference_mode()
def run():
    template=Path(__file__).with_name('wall_review.html').read_text(encoding='utf8')
    rows=locked()
    enc,net=StreamEncoder(),decoder()
    scene=RoadScene(enc.encode(Clip(SAMPLE),36,'day'),net)
    first=scene.render(49)[1]
    sweep={}
    for a in range(9,100):
        sweep[a]=views(scene,a,WEB/str(a))
    delta=int((scene.render(49)[1].int()-first.int()).abs().max())
    assert delta<=1
    for mode in MODES:
        file=f'wall-{mode}.png'
        (ROOT/file).write_bytes((WEB/'49'/file).read_bytes())
    print('Screenshot',sweep[49],'return max',delta,flush=True)
    for i in sorted({r['name'] for r in rows}):
        clip=Clip(directory(int(i)))
        for t in sorted({r['t'] for r in rows if r['name']==i}):
            scene=RoadScene(enc.encode(clip,t,'day'),net)
            for r in rows:
                if (r['name'],r['t'])!=(i,t): continue
                a=r['yaw']
                stem=f'{i}-{t}-{a}'
                r['stem']=stem
                r['hidden']=views(scene,a,ROOT/stem)
        print('Checked',i,flush=True)

    # Only the offline evaluation below opens simulator images.
    sheet(ROOT/'wall-comparison.png',[
        (('Local cut  /  f36  +49 deg',ROOT/'wall-local.png'),('Hide blocking structures',ROOT/'wall-road.png')),
        (('Simulator  /  physical view',OUT/'ped-holdout/49/truth-with-ego-00036.png'),
         ('Simulator  /  buildings off (diagnostic)',OUT/'layers/reveal/ped-holdout-36-49-rgb.png'))])
    scores=[]
    for r in rows:
        stem=r['stem']
        base=ROOT/r['name']/str(r['yaw'])
        reveal=ROOT/'layers/reveal'
        orig=read(base/f"classes-{r['t']:05d}.png")[:,:,0]
        label=read(reveal/f'{stem}-label.png')[:,:,0]
        check=read(reveal/f'{stem}-check.png')[:,:,0]
        roi=(orig==7)&np.isin(label,[2,3,4])&(check==0)
        truth=read(reveal/f'{stem}-rgb.png').astype(float)
        photo=read(base/f"truth-with-ego-{r['t']:05d}.png").astype(float)
        imgs={k:read(ROOT/stem/f'wall-{k}.png') for k in MODES}
        err={}
        for name,m,target in [('behind',roi,truth),('visible',np.isin(orig,[2,3,4]),photo)]:
            err[name]=dict(n=int(m.sum()),**{k:float(np.abs(v[m]-target[m]).sum()/765) for k,v in imgs.items()})
        scores.append(dict(stem=stem,hidden=r['hidden'],err=err,
            changed=int(np.any(imgs['local']!=imgs['road'],axis=2).sum()),
            vs_all=int(np.any(imgs['all']!=imgs['road'],axis=2).sum())))
    summary={}
    for k in ['behind','visible']:
        n=sum(r['err'][k]['n'] for r in scores)
        summary[k]=dict(pixels=n,views=sum(r['err'][k]['n']>0 for r in scores),
            **{m:sum(r['err'][k][m] for r in scores)/n if n else None for m in MODES})
    summary.update(changed=sum(r['changed']>0 for r in scores),vs_all=sum(r['vs_all']>0 for r in scores))
    print(summary,flush=True)
    dump(WEB/'results.json',dict(summary=summary,regression=scores,sweep=sweep,return_max=delta,
        source=digest(ROOT/'layers/lock.json'),renderer=digest(Path(__file__).with_name('stream_walls.py'))))
    example=max(scores,key=lambda r:r['vs_all'])['stem']
    sheet(ROOT/'wall-background.png',[(('Keep unobstructed structures  /  '+example,ROOT/example/'wall-road.png'),
                                       ('Hide all identified structures',ROOT/example/'wall-all.png'))])
    (WEB/'index.html').write_text(template.replace('/*STEMS*/',json.dumps([r['stem'] for r in scores])),encoding='utf8')

if __name__=='__main__':run()

