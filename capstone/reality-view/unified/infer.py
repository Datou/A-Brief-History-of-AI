"""Reusable shared weights -> metric scene Gaussians; no scene optimizer or weight deletion."""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from data import Clip, atomic_save, fingerprint, make_episode, sensor_signature
from model import VERSION, Reconstructor, render, target_to_device, to_device, world


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('clip')
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--frames', nargs='+', type=int, required=True)
    ap.add_argument('--source-step', type=int, help='Source frame step; default 1 for all-actor models, otherwise 4')
    args = ap.parse_args()
    torch.set_num_threads(2)
    ck = torch.load(args.checkpoint, weights_only=False, map_location='cuda')
    if ck['version'] != VERSION:
        raise ValueError('Incompatible shared checkpoint')
    if ck.get('motion_consistency'):
        from motion import code_hash
        if ck['motion_code_hash']!=code_hash():raise ValueError('Checkpoint source motion policy changed')
    model = Reconstructor(**ck['config']).cuda()
    model.load_state_dict(ck['model']); model.eval()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    checkpoint_hash = fingerprint(args.checkpoint)
    source_step = args.source_step or (1 if ck.get('articulated_single') or ck.get('include_stationary') else 4)
    if source_step < 1:
        ap.error('--source-step must be positive')
    for frame in args.frames:
        offsets = (-2*source_step, -source_step, source_step, 2*source_step)
        destination = out / f'scene-{frame:04d}.pt'
        if destination.exists():
            saved = torch.load(destination, weights_only=False, map_location='cpu')
            if (saved['version'] != VERSION or saved['frame'] != frame or saved['checkpoint_hash'] != checkpoint_hash
                    or saved['source_frames'] != [frame + d for d in offsets]
                    or saved['label_hash'] != fingerprint(Path(args.clip) / 'autolabel.json')
                    or saved['index_hash'] != fingerprint(Path(args.clip) / 'index.json')
                    or saved['sensor_signature'] != sensor_signature(Clip(args.clip))):
                raise ValueError('Saved scene is stale; choose a new output directory')
            print(f'REUSED {destination}', flush=True)
            continue
        raw = make_episode(args.clip, frame, source_offsets=offsets,
                           articulated_single=ck.get('articulated_single', False),
                           include_stationary=ck.get('include_stationary', False),
                           actor_textures=ck.get('actor_textures', False),
                           motion_consistency=ck.get('motion_consistency', False))
        if ck.get('surfaces'):
            from surfaces import surface_parameters
            scales, quats, planar = surface_parameters(raw)
            raw.update(surface_scales=scales, surface_quats=quats, surface_planar=planar)
        if ck.get('pixel_footprints'):
            from resolution import source_footprint
            raw['scale_cap'] = source_footprint(raw,context_pixels=ck.get('context_pixels'))
        episode = to_device(raw, 'cuda')
        with torch.no_grad():
            g = model(episode)
            means, quats = world(g, episode['transform'])
            saved = {k: v.cpu() for k, v in g.items()}
            saved.update(version=VERSION, means_world=means.cpu(), quats_world=quats.cpu(),
                         transform=episode['transform'].cpu(), kind=episode['kind'].cpu(),
                         sky_rgb=episode['sky_rgb'].cpu(), K=episode['K'].cpu(),
                         width=raw['width'], height=raw['height'], clip=raw['clip'],
                         track_ids=raw['track_ids'], frame=frame, source_frames=raw['source_frames'],
                         label_hash=raw['label_hash'], index_hash=raw['index_hash'],
                         sensor_signature=raw['sensor_signature'],
                         checkpoint_hash=checkpoint_hash, checkpoint_step=ck['step'],
                         actor_textures=raw['actor_textures'], pixel_footprints=ck.get('pixel_footprints',False),
                         context_pixels=ck.get('context_pixels'),
                         motion_consistency=raw.get('motion_consistency',False),
                         motion_code_hash=raw.get('motion_code_hash'),track_aliases=raw.get('track_aliases'),
                         motion_diagnostics=raw.get('motion_diagnostics'),
                         note='Prior queries are unobserved. Ground texture samples are source RGB on estimated surfaces, not new LiDAR hits.')
            # Images finish before the scene commit marker, so a retry can repair an interrupted frame.
            for cam, target in enumerate(raw['targets']):
                rgb, _, _, _ = render(g, episode, target_to_device(target, 'cuda'))
                image = (rgb.clamp(0, 1).cpu().numpy() * 255).astype('uint8')
                Image.fromarray(image).save(out / f'{frame:04d}-cam{cam}.jpg', quality=93)
            atomic_save(saved, destination)
        print(f'PREDICTED {destination}: {len(means)} Gaussians; optimizer steps=0', flush=True)
    (out / 'metadata.json').write_text(json.dumps({'version': VERSION, 'checkpoint_hash': checkpoint_hash,
                                                  'frames': args.frames, 'scene_optimizer_steps': 0}, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
