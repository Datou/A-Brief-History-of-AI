"""Prepare exact uncompressed source/PCA caches in parallel without changing manifests."""
import argparse
import json
from pathlib import Path
import torch
from data import load_episode
from derived_cache import DEFAULT, cache_path, write
from surfaces import surface_parameters


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--manifest',required=True)
    ap.add_argument('--out',default=str(DEFAULT))
    ap.add_argument('--shard',default='0/1')
    ap.add_argument('--also-raw',action='store_true')
    args=ap.parse_args()
    torch.set_num_threads(1)
    part,total=map(int,args.shard.split('/'))
    rows=json.loads(Path(args.manifest).read_text(encoding='utf-8'))['episodes'][part::total]
    for i,row in enumerate(rows):
        if cache_path(row['path'],True,args.out).exists():continue
        episode=load_episode(row['path'])
        if args.also_raw and not cache_path(row['path'],False,args.out).exists():
            write(episode,row['path'],False,args.out)
        scales,quats,planar=surface_parameters(episode)
        episode.update(surface_scales=scales,surface_quats=quats,surface_planar=planar)
        write(episode,row['path'],True,args.out)
        print(f'{i+1}/{len(rows)} {row["clip"]}',flush=True)


if __name__=='__main__':main()
