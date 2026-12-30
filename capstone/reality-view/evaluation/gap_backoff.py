"""Exploratory fallback for high-support, truncated walls with no reliable match."""
import json
import hashlib
from pathlib import Path
import numpy as np
from gap_audit import ROOT,NAMES,read
from prior_split import FRAMES,YAWS
from geometry640_scene import View
from geometry640_sensors import WORK
from geometry640_render import save
from gap_fill import extend,combine


def fallback(p,bank):
    span=p['hi']-p['lo']
    if p['side']>2 or p['n']<2200 or span<6 or abs(p['x'])>14:
        return
    # Predicted sensor ceiling at the largest horizontal distance.
    ceiling=1.55+np.hypot(p['x'],max(abs(p['lo']-.4),abs(p['hi']-.4)))*np.tan(np.deg2rad(22.5))
    if p['peak']<ceiling-1.0 or p['peak']>ceiling+.65:
        return
    # Estimate the hidden extent from the distribution of censored training
    # planes, keeping a low quantile rather than selecting an unrelated shape.
    eligible=bank[(bank[:,1]>p['top']*.63)&(bank[:,1]<p['top']*1.4)]
    gain=np.median(eligible[:,10:-3],1)-eligible[:,1]
    height=p['peak']+np.clip(np.percentile(gain,55),.85,3.7)
    wall=np.array(p['wall'],float)
    upper=np.array(p['upper'],float)
    color=.68*upper+.32*wall
    p=dict(p,wall=color,upper=color)
    return p,dict(height=np.full(24,height),depth=np.median(eligible[:,9]),
                  rgb=np.median(eligible[:,-3:],axis=0))


def main():
    bank=np.load(ROOT/'bank.npy')
    hashes={}
    for n in NAMES:
        for t in FRAMES:
            pairs=json.loads((ROOT/'planes'/f'{n}-{t}-fits.json').read_text())
            extra=[fallback(p,bank) for p,e in pairs if e is None]
            for yaw in YAWS:
                d=ROOT/'results'/f'{n}-f{t}-yaw{yaw}'
                v=View(WORK,yaw)
                for pair in extra:
                    if pair:
                        extend(v,*pair)
                with np.load(d/'filled.npz') as z:
                    mask=combine(v,z['depth'],z['owner'],read(d/'repair.png'))
                save(v,d,'fallback')
                for ext in ['png','npz']:
                    f=d/('fallback.'+ext)
                    hashes[str(f)]=hashlib.sha256(f.read_bytes()).hexdigest()
                if mask.any():
                    print(n,t,yaw,mask.sum())
    with (ROOT/'extra.json').open('x') as f:
        json.dump(hashes,f,indent=2)


if __name__=='__main__':
    main()
