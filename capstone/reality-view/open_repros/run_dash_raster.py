"""WSL: upstream dashsplat raster.cpp on shared, causal ORV geometry.

This tests the original renderer, NOT the author's full Tesla reconstruction.
The input scene is explicitly converted from isotropic point radii to 3DGS.
"""
import argparse
import ctypes as ct
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

ap=argparse.ArgumentParser();ap.add_argument('--repo',required=True);ap.add_argument('--input',required=True);ap.add_argument('--out',required=True)
args=ap.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
lib=ct.CDLL(str(Path(args.repo)/'pipeline/livemap/raster.so'))
P=ct.c_void_p;I=ct.c_int
lib.raster.argtypes=[P,I,ct.c_float,I,P,P,I,I,I,P];lib.raster.restype=None
rows=[]
for path in sorted(Path(args.input).glob('gaussians-*.npz')):
    z=np.load(path);n=len(z['xyz']);a=np.zeros((n,25),np.float32)
    a[:,:3]=z['xyz'];a[:,5]=1.;a[:,6:9]=(z['rgb']-.5)/.28209479
    a[:,9]=np.log(.95/.05);a[:,10:13]=np.log(np.maximum(z['radius'][:,None]*.6,1e-4))
    a[:,13]=1.;a[:,17]=-1e9;a[:,18]=1e9
    camera=np.ascontiguousarray(np.repeat(np.linalg.inv(z['T_cw'])[None],33,axis=0),np.float64)
    k=z['K'];K=np.array([k[0,0],k[1,1],k[0,2],k[1,2],0,0,0,0],np.float64)
    frame=np.zeros((360,640,6),np.float32);frame[:,:,:3]=[22,26,30]
    t=time.perf_counter();lib.raster(a.ctypes.data,n,0.,0,camera.ctypes.data,K.ctypes.data,0,640,360,frame.ctypes.data)
    elapsed=time.perf_counter()-t
    stem=path.stem.split('-')[-1]
    Image.fromarray(frame[:,:,:3].clip(0,255).astype(np.uint8)).save(out/f'dash-{stem}.png')
    np.save(out/f'coverage-{stem}.npy',frame[:,:,3])
    rows.append(dict(frame=int(stem),gaussians=n,render_s=elapsed,coverage_gt_05=float((frame[:,:,3]>.5).mean())))
    print(rows[-1],flush=True)
(out/'protocol.json').write_text(json.dumps(dict(project='dashsplat',stage='original C++ renderer component ONLY',
    full_pipeline=False,geometry_source=str(Path(args.input)),conversion='isotropic sigma=0.6*radius, opacity=.95, SH DC from RGB; no fitting',
    camera='exact K and T_cw exported at the causal reconstruction tick; no future static map',rows=rows),indent=2))
