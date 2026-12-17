"""Attach extra replay RGB geometry without changing the original near-field input.

The additional capture is declared, checked against original sensor images and
mapped to the same sensor-only pose frame. No audit is read here.
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

ap=argparse.ArgumentParser();ap.add_argument('--surfaces',required=True);ap.add_argument('--clip',required=True)
ap.add_argument('--poses',required=True);ap.add_argument('--out',required=True);args=ap.parse_args()
data=dict(np.load(args.surfaces));meta=json.loads(str(data['metadata']));extra=Path(meta['clip']);original=Path(args.clip)
protocol=json.loads((extra/'capture-protocol.json').read_text())
assert Path(protocol['replay_source']).resolve()==original.resolve(),'Extra capture has a different source'
a=json.loads((extra/'index.json').read_text());b=json.loads((original/'index.json').read_text())
n=meta['input_max_frame']+1;assert a['frames']==b['frames'][:n]
assert a['lidar']==b['lidar']
extra_ranges=(extra/'ranges.bin').read_bytes()
with (original/'ranges.bin').open('rb') as handle:assert handle.read(len(extra_ranges))==extra_ranges
za=np.load(meta['pose_file']);zb=np.load(args.poses);assert np.allclose(za['poses'],zb['poses'],atol=1e-7,rtol=0)
scales=[];errors=[]
for k,(ca,cb) in enumerate(zip(a['calib'],b['calib'])):
    assert ca['fovY']==cb['fovY'] and ca['c2e']==cb['c2e']
    scale=cb['w']/ca['w'];assert cb['h']/ca['h']==scale;scales.append(scale)
    for f in range(n):
        hi=cv2.imread(str(extra/f'images/{f:05d}_c{k}.jpg'));lo=cv2.imread(str(original/f'images/{f:05d}_c{k}.jpg'))
        resized=cv2.resize(hi,lo.shape[1::-1],interpolation=cv2.INTER_AREA)
        errors.append(float(abs(resized.astype(float)-lo).mean()/255))
assert max(errors)<.012,('Extra RGB replay differs from source',max(errors))
for k,scale in enumerate(scales):data['uv'][data['ci']==k]*=scale
meta.update(clip=str(original.resolve()),pose_file=str(Path(args.poses).resolve()),
    pose_sha256=hashlib.sha256(Path(args.poses).read_bytes()).hexdigest(),additional_rgb_capture=str(extra.resolve()),
    additional_rgb_max_downsampled_l1=max(errors),near_field_input_unchanged=True)
data['metadata']=json.dumps(meta);np.savez_compressed(args.out,**data);print(meta,flush=True)
