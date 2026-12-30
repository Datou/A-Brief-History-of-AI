"""Freeze a paired display test before generating any new simulator references."""
import hashlib,json,subprocess,argparse
from concurrent.futures import ThreadPoolExecutor
import torch
from shared_model import Clip,OUT,HERE,WEIGHT
from shared_data import LAGS,TIMES,digest,TRAIN,VAL,TEST
from shared_eval import save,dump,verify
from shared_live import decoder
from shared_stream import StreamEncoder,SurfaceScene,FastScene

ROOT=OUT/'stream'
IDS=(469106,469107)
YAWS=(-41,19,53,98)
def directory(i): return OUT/f'people/motion-{i}-city'
def signature():
    assert not set(IDS).intersection(TRAIN+VAL+TEST+(446804,457905))
    seen=set()
    inputs={}
    for i in IDS:
        d=directory(i)
        clip=Clip(d)
        assert clip.idx['seed']==i and clip.n==80
        rh=digest(d/'ranges.bin')
        assert rh not in seen
        seen.add(rh)
        h=hashlib.sha256()
        for t in sorted({t-lag for t in TIMES for lag in LAGS}):
            for path in clip.idx['frames'][t]['imgs']:
                h.update((d/path).read_bytes())
        inputs[str(i)]=dict(rgb=h.hexdigest(),ranges=rh,index=digest(d/'index.json'))
    return dict(inputs=inputs,net=digest(OUT/'rv.pt'),backbone=digest(WEIGHT),
        code={n:digest(HERE/n) for n in ('shared_model.py','shared_fast.py','shared_layers.py','shared_display.py',
             'shared_stream.py','shared_live.py','shared_motion.mjs','stream_eval.py')})

@torch.inference_mode()
def freeze():
    verify()
    sig=signature()
    ROOT.mkdir(parents=True,exist_ok=True)
    enc=StreamEncoder()
    net=decoder()
    rows=[]
    for i in IDS:
        clip=Clip(directory(i))
        for t in TIMES:
            state=enc.encode(clip,t,'day')
            drive=state['drive'].clone()
            old=FastScene(state,net)
            new=SurfaceScene(state,net)
            for a in YAWS:
                before,on,old_hits=old.render(a)
                now,after,hits=new.render(a)
                assert torch.equal(drive,state['drive'])
                if not hits: assert torch.equal(now,after)
                root=ROOT/f'{i}-{t}-{a}'
                root.mkdir(exist_ok=True)
                files={name:save(root/f'{name}.png',v) for name,v in
                        [('old',before),('old-cut',on),('new',now),('new-cut',after)]}
                rows.append(dict(name=str(i),t=t,yaw=a,files=files,hits=hits,old_hits=old_hits))
        print('predicted',i,len(rows),flush=True)
    assert sig==signature()
    dump(make_lock(),dict(signature=sig,rows=rows))

def make_lock():
    (ROOT/'layers').mkdir(exist_ok=True)
    return ROOT/'layers/lock.json'

def locked():
    m=json.loads((ROOT/'layers/lock.json').read_text())
    if m['signature']!=signature(): raise RuntimeError('Stale inputs, weights or code')
    rows=m['rows']
    expected=[(str(i),t,a) for i in IDS for t in TIMES for a in YAWS]
    if [(r['name'],r['t'],r['yaw']) for r in rows]!=expected: raise ValueError('Incomplete test matrix')
    for r in rows:
        for k in ('old','new','old-cut','new-cut'):
            p,h=r['files'][k]
            if digest(OUT/p)!=h: raise RuntimeError(f'Changed {p}')
    return rows

def references():
    locked()
    import shared_people as people
    for i in IDS:
        people.D=directory(i)
        people.ROOT=ROOT/str(i)
        people.ROOT.mkdir(exist_ok=True)
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(people.reference,YAWS))
        print('references',i,flush=True)
    subprocess.run(['node',HERE/'shared_reveal.mjs',ROOT],check=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--resume',action='store_true')
    if not ap.parse_args().resume: freeze()
    references()
