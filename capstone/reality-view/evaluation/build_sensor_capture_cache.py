"""Convert the fresh sensor-only capture into self-supervised records.

The capture contains RGB, range images and CAN only.  Detection files are
generated from the local LiDAR detector and are kept in a separate cache.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from geometry640_sensors import Clip, CausalClip
from geometry640_scene import build_scans
from geometry640_texture import cameras
from geometry640_facades import envelopes
from scene_features import objects, road_features
from geometry640_vehicles import fit_bodies
from geometry640_scene import local
from scene_features import BODY_SCALE

ROOT=Path('D:/brilliant/out/check/sensor-v3')
FRAMES=(16,34,54,71)


def measure(name, t, cache, root=ROOT):
    clip=Clip(root/'logs'/name)
    dets=[json.loads((cache/f'det-{i}.json').read_text()) for i in range(t+1)]
    stream=CausalClip(root/'logs'/name, detections=dets+[[]]*(clip.n-len(dets)),
                     stable_objects=True, merge_fragments=True)
    scans, poses=build_scans(stream, name, t, cache.parent, False)
    cameras(scans, stream)
    return scans, poses


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=ROOT); ap.add_argument('--out',type=Path,default=None); ap.add_argument('--detect',action='store_true'); args=ap.parse_args()
    root=args.root; args.out=args.out or root/'records'
    args.out.mkdir(parents=True,exist_ok=True)
    clips=sorted(p.parent.name for p in (root/'logs').glob('*/index.json'))
    train=[x for x in clips if x.startswith('learn-')]
    val=[x for x in clips if x.startswith('val-')]
    if not val and len(train)>1:
        val=[train.pop()]
    test=[x for x in clips if x.startswith('unseen-') or x.startswith('blind-')]
    if args.detect:
        from detect import Detector
        detector=Detector()
        for name in clips:
            cache=root/'cache'/name; cache.mkdir(parents=True,exist_ok=True)
            n=len(json.loads((root/'logs'/name/'index.json').read_text())['frames'])
            for i in range(n):
                f=cache/f'det-{i}.json'
                if not f.exists():
                    det,_=detector.detect(Clip(root/'logs'/name),i)
                    f.write_text(json.dumps(det,default=float))
            print('detections',name,flush=True)
        del detector
    idx={'version':'sensor-capture-selfsup-v2','train':[],'val':[],'test':[]}
    for split,names in [('train',train),('val',val),('test',test)]:
        for name in names:
            for t in FRAMES:
                cache=root/'cache'/name
                scans,poses=measure(name,t,cache,root)
                old_scans,old_poses=scans[:-1],poses[:-1]
                blocks=envelopes(old_scans,old_poses)
                old_bodies,bx,rx=objects(old_scans,blocks)
                new_bodies=fit_bodies(scans)
                by=[]; matched=[]
                for b in old_bodies:
                    a=next((x for x in new_bodies if x['id']==b['id']),None)
                    matched.append(a is not None)
                    if a is None:
                        by.append(np.zeros(13,np.float32)); continue
                    d=np.r_[np.zeros(2),np.asarray(a['size'])-np.asarray(b['size']),
                            np.zeros(2),np.asarray(a.get('color',b['color']))-np.asarray(b.get('color',a['color'])),
                            np.asarray(a.get('glass',b.get('glass',[20,30,39])))-np.asarray(b.get('glass',a.get('glass',[20,30,39])))]
                    by.append((d/BODY_SCALE).astype(np.float32))
                target_delta=np.asarray(by,np.float32).reshape(-1,13)
                rec=dict(bx=torch.from_numpy(bx.astype('float32')),rx=torch.from_numpy(rx.astype('float32')),
                         target_delta=torch.from_numpy(target_delta),
                         matched=torch.tensor(matched,dtype=torch.bool),
                         road_in=torch.from_numpy(road_features(old_scans,old_poses).astype('uint8')),
                         road_target=torch.from_numpy(road_features(scans,poses).astype('uint8')),
                         meta=dict(clip=name,frame=t,n_scans=len(scans),objects=len(bx),roofs=len(rx)))
                dst=args.out/f'{split}-{name}-f{t:03d}.pt'; torch.save(rec,dst)
                idx[split].append(dict(file=dst.name,**rec['meta']))
                print(split,name,t,len(bx),len(rx),flush=True)
    (args.out/'index.json').write_text(json.dumps(idx,indent=2))
    print({k:len(v) for k,v in idx.items()})


if __name__=='__main__': main()
