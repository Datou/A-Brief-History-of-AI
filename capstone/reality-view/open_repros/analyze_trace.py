"""Evaluation only: label stage losses with independently rendered building masks."""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from PIL import Image,ImageDraw

ap=argparse.ArgumentParser();ap.add_argument('--input',required=True);ap.add_argument('--truth',required=True);args=ap.parse_args()
r=Path(args.input);gt=Path(args.truth);st=r/'stages';n=69
load=lambda name:dict(np.load(st/f'{name}.npz'))
mono=load('mono_fused');edge=load('mono_edges');valid=load('valid_pixels');emitted=load('emitted');selected=load('static_selected')
H,W=valid['D'].shape[1:];masks=[];depths=[]
for k in range(6):
    label=np.asarray(Image.open(gt/f'source-classes-{n:05d}-c{k}.png'))[:,:,0]
    d=np.asarray(Image.open(gt/f'source-depth-{n:05d}-c{k}.png')).astype(np.int32)
    z=(d[:,:,0]*256+d[:,:,1])/100
    # Exact source-grid pixel centres, not resized soft semantic labels.
    ys=((np.arange(H)+.5)*label.shape[0]/H).astype(int);xs=((np.arange(W)+.5)*label.shape[1]/W).astype(int)
    masks.append(label[np.ix_(ys,xs)]==7);depths.append(z[np.ix_(ys,xs)])
mask=np.stack(masks);truth=np.stack(depths);rows=[]
gates={'RGB building pixels':np.ones_like(mask),'measured LiDAR':load('lidar_projected')['D']<1e5,
       'mono positive':mono['dense']>0,'mono within 120m':(mono['dense']>0)&(mono['dense']<120),
       'mono after edge filter':edge['dense']<120,'not classified sky':~mono['sky'],
       'hybrid within 120m':valid['D']<120,'valid emitted pixel':valid['valid']}
ci,gi,gj=emitted['ci'],emitted['gi'],emitted['gj'];b=mask[ci,gi,gj]
for name,g in gates.items():
    rows.append(dict(stage=name,pixels=int((g&mask).sum()),fraction=float((g&mask).sum()/mask.sum())))
for name,keep in [('emitted static',emitted['box']==-1),('after static edge filter',selected['st'])]:
    rows.append(dict(stage=name,pixels=int((b&keep).sum()),fraction=float((b&keep).sum()/mask.sum())))
error={}
for name,d in [('mono',mono['dense']),('hybrid',valid['D'])]:
    ok=mask&(d>0)&(d<300);error[name]=dict(valid=int(ok.sum()),median_abs_depth_error_m=float(np.median(abs(d[ok]-truth[ok]))))
result=dict(evaluation_only=True,building_pixels=int(mask.sum()),stages=rows,depth_errors=error,
    true_building_within_60m=int((mask&(truth<60)).sum()),true_building_within_120m=int((mask&(truth<120)).sum()))
if (r/'map-gates.npz').exists():
    # Follow the EXACT fixed-size map voxel of each emitted building pixel.
    # This is a retention diagnostic, not proof that its estimated depth is right.
    cfg=yaml.safe_load((r/'config.yaml').read_text());assert not cfg.get('map_lod',False),'Use per-level voxel keys for map_lod'
    gm=np.load(r/'map-gates.npz');cell=cfg['voxel_m']
    def keys(xyz):
        ijk=(np.floor(xyz/cell).astype(np.int64)+(1<<19)).clip(0,(1<<20)-1)
        return (ijk[:,0]<<40)|(ijk[:,1]<<20)|ijk[:,2]
    mk=keys(gm['xyz']);order=np.argsort(mk);mk=mk[order]
    ids=np.flatnonzero(b&selected['st']);ek=keys(emitted['pw'][ids]);pos=np.searchsorted(mk,ek).clip(0,len(mk)-1)
    exists=mk[pos]==ek;mapped=order[pos];counts=dict(selected_building_pixels=len(ids),stored_in_exact_voxel=int(exists.sum()))
    keep=exists.copy()
    for gate in ('obs','persist','dense'):
        keep&=gm[gate][mapped];counts['after_'+gate]=int(keep.sum())
    if 'visible' in gm:counts['actual_visible_voxel']=int((exists&gm['visible'][mapped]).sum())
    counts['caveat']='Exact 2.5cm voxel diagnostic only; do not use for map_lod=True. Gates exclude clean_render/composition and farflag override.'
    result['map_retention']=counts
(r/'stage-audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
canvas=Image.new('RGB',(480*4,316),'#20252b');draw=ImageDraw.Draw(canvas)
rgb=Image.open(Path(json.loads((gt/'replay-plan.json').read_text())['source_dir'])/f'images/{n:05d}_c0.jpg')
canvas.paste(rgb,(0,28));draw.text((8,8),'Recorded RGB',fill='white')
for i,(title,g) in enumerate([('GT building',mask),('After depth edge gate',gates['mono after edge filter']&mask),('Emitted building pixels',valid['valid']&mask)],1):
    im=np.zeros((H,W,3),np.uint8);im[g[0]]=[255,180,30]
    canvas.paste(Image.fromarray(im).resize((480,288)),(i*480,28));draw.text((i*480+8,8),title,fill='white')
canvas.save(r/'stage-audit.jpg',quality=94)
