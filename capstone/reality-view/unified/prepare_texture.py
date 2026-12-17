"""Sensor-only dense actor texture episodes; target window/split stays fixed."""
import argparse
import json
from pathlib import Path
import torch
from data import REVISION, atomic_save, load_episode, make_episode
from source_profiles import freeze_targets


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--run',required=True)
    ap.add_argument('--out',required=True)
    ap.add_argument('--split',choices=['all','train','validation','test'],default='validation')
    ap.add_argument('--shard',default='0/1')
    ap.add_argument('--motion-consistency',action='store_true')
    args=ap.parse_args();torch.set_num_threads(1)
    split=json.loads((Path(args.run)/'data_manifest.json').read_text(encoding='utf-8'))
    rows=[dict(r,split=s) for s in ('train','validation','test') for r in split[s]
          if args.split=='all' or args.split==s]
    part,total=map(int,args.shard.split('/'))
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    result=[]
    for row in rows[part::total]:
        previous=load_episode(row['path'])
        destination=out/Path(row['path']).name
        if destination.exists():
            episode=load_episode(destination)
            if (episode.get('revision') != REVISION or not episode.get('actor_textures')
                    or bool(episode.get('motion_consistency'))!=args.motion_consistency
                    or not episode.get('include_stationary') or episode.get('articulated_single')
                    or any(episode[k] != previous[k] for k in
                           ('clip','frame','source_frames','sensor_signature','label_hash','index_hash'))):
                raise ValueError('Stale actor texture episode')
            if args.motion_consistency:
                from motion import code_hash
                if episode['motion_code_hash']!=code_hash():raise ValueError('Stale source motion policy')
            freeze_targets(episode,previous)  # Validate unchanged RGB/depth/cameras, too.
            if any(not torch.equal(a['kind'],b['kind']) for a,b in zip(episode['targets'],previous['targets'])):
                raise ValueError('Cached texture supervision differs; choose a new output directory')
        else:
            offsets=tuple(f-previous['frame'] for f in previous['source_frames'])
            episode=make_episode(previous['clip'],previous['frame'],source_offsets=offsets,
                                 include_stationary=True,actor_textures=True,motion_consistency=args.motion_consistency)
            episode=freeze_targets(episode,previous)
            atomic_save(episode,destination)
        new=dict(row,path=str(destination.resolve()),points=len(episode['xyz']),
                 kinds=[k for k in (1,2,3,4) if any(int((t['kind']==k).sum())>=8 for t in episode['targets'])])
        result.append(new)
        print(row['clip'],row['frame'],len(episode['xyz']),'points;',episode['actor_texture_samples'],'actor texels',flush=True)
    manifest={'revision':REVISION,'episodes':result,'include_stationary':True,'actor_textures':True}
    if args.motion_consistency:
        from motion import code_hash
        manifest.update(motion_consistency=True,motion_code_hash=code_hash())
    (out/f'manifest-{part}.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')


if __name__=='__main__':main()
