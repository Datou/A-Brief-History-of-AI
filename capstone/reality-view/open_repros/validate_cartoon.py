"""Evaluation-only, frozen cartoon predictions versus the same 3D camera.

No image registration, exposure fitting or simulator geometry enters inference.
High-resolution replay RGB is a separate input ablation, explicitly labelled.
"""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image,ImageDraw

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'evaluation'))
from score_chase import metrics

ap=argparse.ArgumentParser();ap.add_argument('--manifest',required=True);ap.add_argument('--out',required=True)
args=ap.parse_args();plan=json.loads(Path(args.manifest).read_text());assert plan['evaluation_only']
out=Path(args.out);out.mkdir(parents=True,exist_ok=True);rows=[];checks=[]
read=lambda p:np.asarray(Image.open(p).convert('RGB')).astype(float)/255
for case in plan['cases']:
    f=case['frame'];truth=Path(case['truth']);replay=json.loads((truth/'replay-plan.json').read_text())
    item=next(x for x in replay['frames'] if x['frame']==f)
    ref=read(truth/f'truth-{f:05d}.png');cls=np.asarray(Image.open(truth/f'classes-{f:05d}.png'))[:,:,0]
    panels=[('Same-camera 3D truth',ref)]
    for variant in case['variants']:
        folder=Path(variant['result']);z=np.load(folder/f'gaussians-{f:05d}.npz')
        pose_error=float(abs(np.linalg.inv(z['T_cw'])-item['c2world0']).max())
        K_error=float(abs(z['K']-replay['K']).max())
        assert max(pose_error,K_error)<1e-5,(case['name'],variant['name'],pose_error,K_error)
        source=[]
        for k in range(6):
            a=read(Path(variant['source'])/f'images/{f:05d}_c{k}.jpg')
            b=read(truth/f'source-{f:05d}-c{k}.jpg')
            if a.shape!=b.shape:
                assert variant.get('new_highres_rgb_capture'), 'Undeclared change of input resolution'
                a=cv2.resize(a,b.shape[1::-1],interpolation=cv2.INTER_AREA)
            source.append(float(abs(a-b).mean()))
        assert max(source)<.01,(case['name'],variant['name'],'Replay/source RGB mismatch',source)
        check=dict(case=case['name'],variant=variant['name'],pose_error=pose_error,K_error=K_error,
            source_rgb_max_l1=max(source),new_highres_rgb_capture=bool(variant.get('new_highres_rgb_capture')))
        protocol=json.loads((folder/'protocol.json').read_text())
        if protocol.get('additional_rgb_capture'):
            extra=variant['additional_rgb_source']
            assert Path(extra).resolve()==Path(protocol['additional_rgb_capture']).resolve()
            errors=[]
            for k in range(6):
                a=read(Path(extra)/f'images/{f:05d}_c{k}.jpg');b=read(truth/f'source-{f:05d}-c{k}.jpg')
                a=cv2.resize(a,b.shape[1::-1],interpolation=cv2.INTER_AREA);errors.append(float(abs(a-b).mean()))
            assert max(errors)<.01,('Additional RGB replay mismatch',errors)
            check['additional_rgb_source']=extra;check['additional_rgb_max_l1']=max(errors)
        checks.append(check)
        pred=read(folder/f'orv-{f:05d}.png');assert pred.shape==ref.shape
        row=dict(case=case['name'],variant=variant['name'],**metrics(ref,pred,cls))
        for name,mask in [('building',cls==7),('sky',cls==8)]:
            row[name+'_pixels']=int(mask.sum())
            if mask.any():row[name+'_rgb_l1']=float(abs(pred-ref)[mask].mean())
        rows.append(row);panels.append((variant['name'],pred))
    canvas=Image.new('RGB',(640*len(panels),388),'#20252b');draw=ImageDraw.Draw(canvas)
    for col,(name,im) in enumerate(panels):
        canvas.paste(Image.fromarray((im.clip(0,1)*255).round().astype(np.uint8)),(640*col,28))
        draw.text((640*col+8,8),name,fill='white')
    canvas.save(out/f"{case['name']}.jpg",quality=95)
(out/'scores.json').write_text(json.dumps(dict(evaluation_only=True,rows=rows,checks=checks,
    caveats=['Endpoint-only reconstruction; context revised using input prefix.',
        'Two diagnostic frames do not establish whole-dataset accuracy.',
        'High-resolution capture changes RGB input, not weights or query camera.',
        'Ground markings are a bright-ground proxy, not semantic lane labels.']),indent=2))
print(json.dumps(rows,indent=2))
