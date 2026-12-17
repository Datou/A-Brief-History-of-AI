"""Source-only pedestrian temporal A/B; reuse all unaffected episode caches."""
import argparse
import json
from pathlib import Path

from data import REVISION, atomic_save, load_episode, make_episode, reconstruction_tracks, track_at
from train import read_episode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--include-stationary', action='store_true')
    ap.add_argument('--shard', default='0/1')
    args = ap.parse_args()
    original = json.loads(Path(args.manifest).read_text(encoding='utf-8'))
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    shard, shards = map(int, args.shard.split('/'))
    clips = sorted({r['clip'] for r in original['episodes']})
    selected = set(clips[shard::shards])
    for row in original['episodes']:
        if row['clip'] not in selected:
            continue
        new = dict(row)
        if 4 in row['kinds'] or args.include_stationary:
            raw = read_episode(row)
            if args.include_stationary:
                labels = json.loads((Path(raw['clip']) / 'autolabel.json').read_text(encoding='utf-8'))
                added = [t for t in reconstruction_tracks(labels, True) if t['id'] not in raw['track_ids']
                         and track_at(t, raw['frame']) is not None
                         and any(track_at(t, f) is not None for f in raw['source_frames'])]
                if not added and 4 not in row['kinds']:
                    rows.append(new)
                    continue
            destination = out / Path(row['path']).name
            if destination.exists():
                episode = load_episode(destination)
                if (episode['revision'] != REVISION or not episode.get('articulated_single')
                        or bool(episode.get('include_stationary')) != args.include_stationary
                        or episode['label_hash'] != raw['label_hash']
                        or episode['index_hash'] != raw['index_hash']
                        or episode['sensor_signature'] != raw['sensor_signature']):
                    raise ValueError('Stale articulated cache')
            else:
                offsets = tuple(f - raw['frame'] for f in raw['source_frames'])
                episode = make_episode(raw['clip'], raw['frame'], source_offsets=offsets, articulated_single=True,
                                       include_stationary=args.include_stationary)
                atomic_save(episode, destination)
            new['path'] = str(destination.resolve())
            new['points'] = len(episode['xyz'])
            new['kinds'] = [k for k in (1,2,3,4) if any(int((t['kind']==k).sum())>=8 for t in episode['targets'])]
            print(row['clip'], row['frame'], 'shared actor source profile', flush=True)
        rows.append(new)
    result = dict(original, episodes=rows, articulated_single=True, include_stationary=args.include_stationary)
    name = f'manifest-{shard}.json' if shards > 1 else 'manifest.json'
    (out/name).write_text(json.dumps(result, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
