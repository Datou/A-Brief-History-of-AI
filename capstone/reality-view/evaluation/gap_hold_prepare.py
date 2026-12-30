"""Recompute test detections on CPU from the sensor logs alone."""
import json
import time
import torch
from gap_audit import ROOT
from gap_holdout import HOLD,TIMES
from geometry640_sensors import Clip
from prior_split import FRAMES
from detect import Detector

def prepare(names,frames):
    torch.set_num_threads(3)
    det=Detector(device='cpu')
    for name in names:
        d=ROOT/'logs'/name
        deadline=time.time()+300
        while not (d/'index.json').exists():
            if time.time()>deadline:
                raise RuntimeError(name)
            time.sleep(3)
        clip=Clip(d)
        cache=ROOT/'cache'/name
        cache.mkdir(parents=True,exist_ok=True)
        for t in range(max(frames)+1):
            out=cache/f'det-{t}.json'
            if not out.exists():
                items,_=det.detect(clip,t)
                out.write_text(json.dumps(items,default=float))
            if t%16==0:
                print(name,t,flush=True)


if __name__=='__main__':
    prepare(HOLD,TIMES)
