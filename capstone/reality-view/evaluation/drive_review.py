"""Generate RV first, then score only bare layers against the simulator without ego."""
import argparse,json
from concurrent.futures import ThreadPoolExecutor
import cv2,numpy as np,torch
from shared_model import OUT,HERE,WEIGHT,Clip
from shared_stream import StreamEncoder,measured
from stream_walls import RoadScene
from shared_live import decoder
from shared_eval import save,dump,digest
from shared_data import TRAIN,TEST,VAL,TIMES
from shared_score import sheet
from gap_audit import read
from drive_surface import ROOT,DriveView,Driver,overlay,HEIGHT

CROSS=482321
assert CROSS not in TRAIN+TEST+VAL+(469106,469107,457905)
BLIND=OUT/f'people/aligned-{CROSS}-city'
ANGLES=(-27,23,61,89)
LOCK=ROOT/'blind.json'

class Prior(RoadScene):
    @staticmethod
    def compose(net,x,z,ez,avatar,road):
        return measured(net,x,z,torch.full_like(ez,torch.inf),avatar,road)

def signature():
    paths=[WEIGHT,OUT/'rv.pt',BLIND/'index.json',BLIND/'ranges.bin',ROOT/'hero.bin',ROOT/'geometry640_raster.dll']
    paths += [HERE/"../../../_audit/jev/src/gpu-lidar.js"]
    paths += [HERE/k for k in ('drive_surface.py','drive_intent.mjs','crossing.mjs','drive_review.py',
             'shared_stream.py','stream_walls.py','shared_model.py','shared_live.py','shared_fast.py')]
    paths += [HERE/'../../drive-harness/src'/k for k in ('policy-bev-baseline.js','controller.js','action.js')]
    idx=json.loads((BLIND/'index.json').read_text())
    assert idx['seed']==CROSS and len(idx['frames'])==80
    paths.extend(BLIND/p for t in sorted({t-l for t in TIMES for l in [0,2,4]}) for p in idx['frames'][t]['imgs'])
    return {str(p):digest(p) for p in paths}

@torch.inference_mode()
def predict(blind):
    enc,net=StreamEncoder(),decoder()
    cases=[(BLIND,TIMES,ANGLES)] if blind else [
        (OUT/'people/stress-457905-city',(36,),(49,)),
        *((OUT/f'people/motion-{i}-city',TIMES,(-41,19,53,98)) for i in [469106,469107])]
    rows=[]
    with Driver() as driver:
        for src,times,angles in cases:
            clip=Clip(src)
            name=str(clip.idx['seed'])
            for t in times:
                state=enc.encode(clip,t,'day')
                drv=state['drive'].clone()
                frame=clip.idx['frames'][t]
                old=Prior(state,net)
                new=DriveView(state,net)
                plan=driver.plan(drv,frame)
                for a in angles:
                    root=ROOT/f'{name}-{t}-{a}'
                    root.mkdir(exist_ok=True)
                    prior=old.render(a)[1]
                    layers=new.reconstruct(a)
                    image=layers[0].clone()
                    hud,ego,alpha=overlay(a,layers,plan)
                    assert torch.equal(image,layers[0]) and torch.equal(drv,state['drive'])
                    assert torch.equal(hud[layers[1]],ego[layers[1]])
                    files={k:save(root/f'{k}.png',img) for k,img in dict(before=prior,rv=image,hud=hud,ego=ego).items()}
                    near=(layers[3].norm(dim=-1)<5.5).byte()*255
                    files['near']=save(root/'near.png',near[...,None].expand(-1,-1,3))
                    rows.append(dict(name=name,t=t,yaw=a,files=files,plan=plan,blue=int((alpha>0).sum())))
                print(name,t,plan['debug']['reason'],round(plan['action']['trajectory'][-1][1],2),flush=True)
    return rows

def check():
    lock=json.loads(LOCK.read_text())
    assert lock['signature']==signature()
    rows=lock['rows']
    assert [(r['name'],r['t'],r['yaw']) for r in rows]==[(str(CROSS),t,a) for t in TIMES for a in ANGLES]
    for r in rows:
        for p,h in r['files'].values():assert digest(OUT/p)==h
    return rows

def references():
    check()
    import shared_people as people
    people.D=BLIND
    people.ROOT=ROOT/str(CROSS)
    people.ROOT.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(people.reference,ANGLES))

def report(rows,blind):
    scores=[]
    for row in rows:
        i,t,a=row['name'],row['t'],row['yaw']
        root=ROOT/f'{i}-{t}-{a}'
        base=(ROOT/i if blind else OUT/'stream'/i)/str(a)
        if i=='457905':base=OUT/'ped-holdout'/str(a)
        truth=base/f'truth-{t:05d}.png'
        gt=read(truth).astype(float)
        labels=read(base/f'visible-{t:05d}.png')[:,:,0]
        near=read(root/'near.png')[:,:,0]>0
        errors=[np.abs(read(root/f'{k}.png')-gt).mean(2)/255 for k in ['before','rv']]
        metrics={}
        contour=cv2.morphologyEx((labels==2).astype(np.uint8),cv2.MORPH_GRADIENT,np.ones((5,5),np.uint8))
        for key,mask in dict(near_ground=(labels==1)&near,ground=labels==1,vehicle=labels==2,vehicle_edge=contour>0,
                motorcycle=labels==3,pedestrian=labels==4,person_rim=(labels==1)&
                (cv2.dilate((labels==4).astype('uint8'),np.ones((19,19),np.uint8))>0)).items():
            metrics[key]=[int(mask.sum()),*[float(e[mask].sum()) for e in errors]]
        scores.append(dict(i=i,t=t,yaw=a,metrics=metrics))
        sheet(root/'compare.png',[(('Previous RV',root/'before.png'),('Updated RV',root/'rv.png')),
           (('Simulator / no ego',truth),(f'Display / SUV + {HEIGHT:.2f} m intent',root/'hud.png'))])
    summary={}
    for k in scores[0]['metrics']:
        n,b,c=np.sum([r['metrics'][k] for r in scores],0)
        if n:summary[k]=dict(n=int(n),before=b/n,after=c/n,change=c/b-1 if b else None)
    dump(ROOT/('blind-scores.json' if blind else 'dev-scores.json'),dict(summary=summary,rows=scores))
    print(summary)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--blind',action='store_true')
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    if args.blind or args.resume:
        if not args.resume:
            if LOCK.exists():raise RuntimeError('Frozen output already exists. Use --resume')
            sig=signature()
            rows=predict(True)
            assert signature()==sig
            dump(LOCK,dict(signature=sig,rows=rows))
        references()
        report(check(),True)
    else:report(predict(False),False)

