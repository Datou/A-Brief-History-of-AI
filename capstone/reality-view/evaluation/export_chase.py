"""Export frozen predictions first, then an evaluation-only simulator replay plan."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);ap.add_argument('--out',required=True)
    ap.add_argument('--clip',default='te-9506-town');ap.add_argument('--anchor',type=int,default=5)
    ap.add_argument('--audit-root',default='E:/reality-data/clips-v1')
    args=ap.parse_args();run=Path(args.run);out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(run/'implementation/capstone/reality-view/unified'))
    from causal_data import CausalClip,prepare
    from rgb_data import device
    from rgb_causal_model import Reconstructor
    from causal_video import Painter,conditions,geometry_view_condition,sample,future_transforms
    from chase import camera
    torch.set_num_threads(4)
    root=Path('E:/reality-data/rgb-reviewed-20261207')/args.clip
    stream=CausalClip(root);anchor=args.anchor;cam=anchor%6
    data=device(prepare(stream,anchor,cam)[0]);c2e,K,spec=camera()
    override=(torch.tensor(c2e,device='cuda'),torch.tensor(K,device='cuda'))
    frames=[]
    for i in range(4):
        seconds=(i+1)*data['dt'];ego,_=future_transforms(data,seconds)
        frames.append(dict(frame=anchor+i+1,seconds=seconds,c2world0=(ego@override[0]).cpu().tolist()))
    models=[]
    split=None
    with torch.no_grad():
        for name,path in [('pilot500',run/'pilot-000500.pt'),('latest',run/'latest.pt')]:
            ck=torch.load(path,map_location='cuda',weights_only=False)
            split=next(s for s,clips in ck['experiment']['splits'].items() if args.clip in clips)
            scene=Reconstructor(**ck['experiment']['scene_config']).cuda().eval();scene.load_state_dict(ck['scene'])
            painter=Painter(**ck['experiment']['painter_config']).cuda().eval();painter.load_state_dict(ck['painter'])
            condition=geometry_view_condition(conditions(scene,data,cam,height=360,width=640,camera_override=override))
            prediction=sample(painter,condition,seed=1)
            for i,record in enumerate(frames):
                for tag,video in [(name,prediction),(name+'-coarse',condition['coarse'])]:
                    array=video[0,i].permute(1,2,0).cpu().numpy()
                    Image.fromarray((array.clip(0,1)*255).round().astype(np.uint8)).save(out/f'{tag}-{record["frame"]:05d}.png')
            models.append(dict(name=name,step=ck['step'],parent_step=ck['experiment'].get('parent',{}).get('step',0),
                checkpoint=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            del scene,painter,ck,condition,prediction
    # This boundary is deliberate: simulator states are read only after all
    # model outputs exist. They never participate in conditioning or training.
    original=Path(args.audit_root)/args.clip
    policy=None
    if (original/'_audit_labels.json').exists():
        audit=json.loads((original/'_audit_labels.json').read_text(encoding='utf-8'))['frames']
        audit_kind='original audit: ego/traffic/pedestrian poses'
    else:
        coverage=json.loads((original/'_coverage.json').read_text(encoding='utf-8'));policy=coverage['catalog']['policy']
        if policy['mode']!='red-light-queue':raise ValueError('Only audited clips or queue coverage replay currently supported')
        audit=[dict(idx=f['idx'],t=f['t'],ego=f['ego'],traffic=[dict(v,type=v['cls']) for v in f['vehicles']],pedestrians=None) for f in coverage['frames']]
        audit_kind='original coverage: ego/traffic poses; pedestrians from replay, not scored'
    index=json.loads((root/'index.json').read_text())
    original_index=json.loads((original/'index.json').read_text())
    assert original_index==index,'Audit replay does not describe this source log'
    for record in frames:
        f=record['frame'];assert audit[f]['idx']==f and audit[f]['t']==index['frames'][f]['t']
        record.update(audit=audit[f],t=index['frames'][f]['t'],previous_audit=audit[f-1])
        for k in range(6):
            image=index['frames'][f]['imgs'][k]
            assert hashlib.sha256((root/image).read_bytes()).digest()==hashlib.sha256((original/image).read_bytes()).digest()
    plan=dict(evaluation_only=True,clip=args.clip,split=split,audit_kind=audit_kind,policy=policy,seed=index['seed'],type=index['type'],hz=index['hz'],anchor=anchor,holdout=cam,
        width=640,height=360,K=K.tolist(),camera=spec,initial_ego=audit[0]['ego'],first_t=index['frames'][0]['t'],
        source_dir=str(root),calib=index['calib'],frames=frames,models=models,
        camera_policy='same predicted causal camera in canonical world0; reference maps it into simulator using frame0 audit pose; no future ego camera supplied to predictor',
        self_car_policy='reference RGB hides ego, matching reconstruction output; separate ego-visible reference and ego mask are exported')
    (out/'replay-plan.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
    print(json.dumps(dict(models=models,frames=[r['frame'] for r in frames],out=str(out)),indent=2))


if __name__=='__main__':main()
