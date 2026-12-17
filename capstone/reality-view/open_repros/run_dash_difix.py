"""Actual upstream dashsplat Difix component on our frozen rendered frames.

Runs its supported NO-reference branch, not a replacement diffusion model.
No ground-truth image is supplied. Padding preserves the camera projection.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);ap.add_argument('--repo',required=True)
ap.add_argument('--input',required=True);ap.add_argument('--out',required=True)
args=ap.parse_args();root=Path(args.root);out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
os.environ['RS']=str(root);os.environ['HF_HUB_OFFLINE']='1'
sys.path.insert(0,str(Path(args.repo)));torch.set_num_threads(4)
sys.path.insert(0,str(root/'Difix3D/src'))
from pipeline.genfill.difix import Difix
from pipeline_difix import DifixPipeline
original=DifixPipeline.from_pretrained
DifixPipeline.from_pretrained=classmethod(lambda cls,name,*a,**kw:original(str(root/'models/difix') if name=='nvidia/difix' else name,*a,**kw))
model=Difix(ref=False,device='cuda');rows=[]
for p in sorted(Path(args.input).glob('dash-*.png')):
    image=np.asarray(Image.open(p).convert('RGB'));h,w=image.shape[:2]
    padded=np.pad(image,((0,(-h)%64),(0,(-w)%64),(0,0)),mode='edge')
    torch.cuda.synchronize();t=time.perf_counter();pred=model(padded,seed=0);torch.cuda.synchronize()
    elapsed=time.perf_counter()-t
    assert pred.shape==padded.shape
    Image.fromarray(pred[:h,:w]).save(out/p.name)
    rows.append(dict(frame=int(p.stem.split('-')[-1]),seconds=elapsed));print(rows[-1],flush=True)
(out/'protocol.json').write_text(json.dumps(dict(project='dashsplat',full_pipeline=False,
    stage='original C++ renderer + original no-reference Difix component',model='nvidia/difix',reference_supplied=False,
    geometry_source=str(Path(args.input)),padding='edge bottom/right to multiple 64, crop back, no scale/camera change',
    peak_cuda_allocated_gb=torch.cuda.max_memory_allocated()/1e9,rows=rows),indent=2))
