"""Freeze both stages, then replay held-out sensor logs for scoring."""
from pathlib import Path
import hashlib
import json
from gap_audit import ROOT,NAMES,read
from prior_split import FRAMES,YAWS
from prior_reference import replay


def freeze():
    files=[ROOT/'bank.npy',ROOT/'repair.pt',ROOT/'train.json']
    files.extend(Path(__file__).with_name('gap_'+k+'.py') for k in ['planes','fill','render','model','prepare'])
    for name in NAMES:
        for t in FRAMES:
            for yaw in YAWS:
                d=ROOT/'results'/f'{name}-f{t}-yaw{yaw}'
                for label in ['vehicle','filled','repair']:
                    p=d/(label+'.png')
                    assert read(p).shape==(360,640,3)
                    files.append(p)
                    if label!='repair':
                        files.append(p.with_suffix('.npz'))
    digests={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    path=ROOT/'frozen.json'
    if path.exists():
        assert json.loads(path.read_text())==digests
    else:
        with path.open('x') as f:
            json.dump(digests,f,indent=2)


if __name__=='__main__':
    freeze()
    ref=ROOT/'reference'
    rows=[r for name in NAMES for yaw in YAWS for r in replay(
        name,yaw,5189,output=ref,extra_root=ROOT)]
    (ref/'visibility.json').write_text(json.dumps(rows,indent=2))
