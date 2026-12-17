"""Evaluate frozen outputs against independently rendered same-camera truth."""
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image,ImageDraw

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'evaluation'))
from score_chase import metrics

root=Path(sys.argv[1]);out=root/'review';out.mkdir(exist_ok=True)
base=Path('D:/brilliant/out/check/reality-3d-truth-20261211')
load=lambda p:np.asarray(Image.open(p).convert('RGB')).astype(np.float64)/255
rows=[];panels={};checks=[]
for short,clip in [('town','te-9506-town'),('queue','tr-queue-10300-city')]:
    orv=root/f'results/orv-{short}-quality';dash=root/f'results/dash-{short}-component'
    for warmed in (False,True):
        truth=root/f'results/truth-{short}-warm' if warmed else base/f'{clip}-f5'
        plan=json.loads((truth/'replay-plan.json').read_text())
        for item in plan['frames']:
            f=item['frame'];z=np.load(orv/f'gaussians-{f:05d}.npz')
            err=float(abs(np.linalg.inv(z['T_cw'])-item['c2world0']).max());kerr=float(abs(z['K']-plan['K']).max())
            assert err<1e-5 and kerr<1e-5,(short,f,err,kerr)
            checks.append(dict(clip=clip,frame=f,pose_error=err,K_error=kerr))
            ref=load(truth/f'truth-{f:05d}.png');cls=np.asarray(Image.open(truth/f'classes-{f:05d}.png'))[:,:,0]
            source=[]
            for k in range(6):
                a=load(Path(plan['source_dir'])/f'images/{f:05d}_c{k}.jpg');b=load(truth/f'source-{f:05d}-c{k}.jpg')
                source.append(float(abs(a-b).mean()))
            assert max(source)<.01,(short,f,source)
            variants={'ORV raw':orv/f'raw-{f:05d}.png','ORV composed':orv/f'orv-{f:05d}.png',
                'ORV generic vehicle completion':root/f'results/orv-{short}-completion/orv-{f:05d}.png',
                'ORV allow far RGB depth':root/f'results/orv-{short}-rgbfar/orv-{f:05d}.png',
                'ORV sparse diagnostic':root/f'results/orv-{short}-sparse/orv-{f:05d}.png',
                'ORV single observation diagnostic':root/f'results/orv-{short}-single/orv-{f:05d}.png',
                'ORV multiscale fusion':root/f'results/orv-{short}-adaptive/orv-{f:05d}.png',
                'ORV live far RGB projection':root/f'results/orv-{short}-livefar/orv-{f:05d}.png',
                'ORV prefix-pose endpoint control':root/f'results/orv-{short}-prefix69/orv-{f:05d}.png',
                'ORV prefix-pose + Large depth':root/f'results/orv-{short}-prefix69-large/orv-{f:05d}.png',
                'dash renderer component':dash/f'dash-{f:05d}.png',
                'ORV Difix masked':root/f'results/orv-{short}-difix/orv-{f:05d}.png',
                'dash Difix component':root/f'results/dash-{short}-difix/dash-{f:05d}.png'}
            images={'3D reference':ref}
            for name,p in variants.items():
                if not p.exists():continue
                if name.startswith('ORV prefix-pose'):
                    q=np.load(p.parent/f'gaussians-{f:05d}.npz')
                    assert abs(q['T_cw']-z['T_cw']).max()<1e-5 and abs(q['K']-z['K']).max()<1e-5,'Pose control changed query camera'
                im=load(p);assert im.shape==ref.shape
                rows.append(dict(clip=clip,frame=f,warmed_up=warmed,variant=name,source_rgb_max_l1=max(source),**metrics(ref,im,cls)))
                images[name]=im
            panels[short,warmed,f]=images
summary=[]
for short,clip in [('town','te-9506-town'),('queue','tr-queue-10300-city')]:
    for warm in (False,True):
        for name in sorted({r['variant'] for r in rows}):
            group=[r for r in rows if r['clip']==clip and r['warmed_up']==warm and r['variant']==name]
            if not group:continue
            keys=set.intersection(*[set(r) for r in group])-{'clip','frame','warmed_up','variant'}
            summary.append(dict(clip=clip,warmed_up=warm,variant=name,frames=len(group),**{k:float(np.mean([r[k] for r in group])) for k in sorted(keys)}))
(out/'scores.json').write_text(json.dumps(dict(summary=summary,per_frame=rows,camera_checks=checks),indent=2))
for warm,tag in [(False,'startup'),(True,'warm')]:
    for mode,names in [('geometry',['3D reference','ORV composed','dash renderer component']),
                       ('repair',['3D reference','ORV Difix masked','dash Difix component'])]:
        canvas=Image.new('RGB',(1920,776),'#20252b');draw=ImageDraw.Draw(canvas)
        for row,short in enumerate(['town','queue']):
            f=69 if warm else 6;images=panels[short,warm,f]
            for col,name in enumerate(names):
                if name not in images:continue
                canvas.paste(Image.fromarray((images[name].clip(0,1)*255).round().astype(np.uint8)),(640*col,388*row+28))
                draw.text((640*col+8,388*row+8),f'{short} f{f} | {name}',fill='white')
        if all(name in panels['town',warm,69 if warm else 6] for name in names):canvas.save(out/f'{tag}-{mode}.jpg',quality=92)
print(json.dumps(summary,indent=2))
