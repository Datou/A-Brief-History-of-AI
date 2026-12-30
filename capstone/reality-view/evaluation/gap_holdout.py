"""Independent validation of the final upper-wall algorithm on three further seeds."""
import argparse
import json
import hashlib
from pathlib import Path
import cv2
import numpy as np
import torch
from gap_audit import ROOT,read
from prior_split import YAWS

HOLD=('hold-292001-city','hold-292002-town','hold-292003-city')
TIMES=(16,34)


def infer():
    import gap_render
    from gap_model import Repair,inputs
    from gap_fill import fill
    from gap_upper import bands,sample,apply
    from geometry640_scene import View
    from geometry640_sensors import Clip,WORK
    from prior_features import predictor
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    car=predictor('car')
    ck=torch.load(ROOT/'repair.pt',weights_only=True,map_location='cpu')
    model=Repair().eval().to(memory_format=torch.channels_last)
    model.load_state_dict(ck['weights'])
    bank=np.load(ROOT/'bank.npy')
    required=[ROOT/'cache'/n/f'det-{t}.json' for n in HOLD for t in range(max(TIMES)+1)]
    missing=[p for p in required if not p.exists()]
    if missing:
        raise RuntimeError(f'missing sensor cache {missing[0]}')
    for n in HOLD:
        for t in TIMES:
            gap_render.run(n,t,car)
            fill(n,t,bank)
            facets=list(bands(*sample(Clip(ROOT/'logs'/n),t),bank))
            for yaw in YAWS:
                d=ROOT/'results'/f'{n}-f{t}-yaw{yaw}'
                with torch.inference_mode():
                    img=model(torch.from_numpy(inputs(d,'filled')).permute(2,0,1)[None])
                    pred=np.rint(img[0].permute(1,2,0).numpy()*255).astype(np.uint8)
                    assert cv2.imwrite(str(d/'repair.png'),pred[:,:,::-1])
                changed=apply(View(WORK,yaw),facets,d)
                print(n,t,yaw,'upper',changed,flush=True)


def seal():
    files=[ROOT/'repair.pt',ROOT/'bank.npy',Path(__file__)]
    files.extend(Path(__file__).with_name('gap_'+name+'.py') for name in
                 ['planes','prepare','upper','render','fill','model'])
    for name in HOLD:
        for t in TIMES:
            for yaw in YAWS:
                d=ROOT/'results'/f'{name}-f{t}-yaw{yaw}'
                for label in ('vehicle','filled','repair','upper'):
                    p=d/(label+'.png')
                    assert read(p).shape==(360,640,3)
                    files.append(p)
                    if label!='repair':
                        files.append(p.with_suffix('.npz'))
    hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    fp=ROOT/'hold_frozen.json'
    if fp.exists():
        assert json.loads(fp.read_text())==hashes
    else:
        with fp.open('x') as f:
            json.dump(hashes,f,indent=2)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['prepare','predict','replay'])
    args=ap.parse_args()
    if args.mode=='prepare':
        from gap_hold_prepare import prepare
        prepare(HOLD,TIMES)
    elif args.mode=='predict':
        frozen=ROOT/'hold_frozen.json'
        if frozen.exists():
            frozen.unlink()
        infer()
        seal()
    else:
        from prior_reference import replay
        seal()
        # Shared baseline and the parameterized prefix detector use the same BEV model.
        helper=Path(__file__).with_name('gap_hold_prepare.py')
        (ROOT/'hold_detector.sha256').write_text(hashlib.sha256(helper.read_bytes()).hexdigest())
        out=ROOT/'reference'
        rows=[r for n in HOLD for yaw in YAWS for r in replay(
            n,yaw,5189,output=out,extra_root=ROOT,indices=TIMES)]
        (out/'hold_visibility.json').write_text(json.dumps(rows,indent=2))
