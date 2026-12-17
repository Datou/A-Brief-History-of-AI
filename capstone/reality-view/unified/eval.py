"""Held-out clips: sensor scaffold vs shared prediction, no per-clip fitting."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from model import VERSION, Reconstructor, render, target_to_device, to_device
from train import evaluate, load_manifest, read_episode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--split', choices=['train', 'validation', 'test'], default='validation')
    ap.add_argument('--checkpoint', default='best.pt')
    ap.add_argument('--surfaces', action='store_true', help='Geometry A/B override on identical weights')
    ap.add_argument('--manifest-override', help='Explicit source-profile A/B on identical target windows; never updates weights')
    ap.add_argument('--pixel-footprints',action='store_true')
    ap.add_argument('--context-pixels',type=float)
    args = ap.parse_args()
    torch.set_num_threads(2)
    run, out = Path(args.run), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    split = json.loads((run / 'data_manifest.json').read_text(encoding='utf-8'))
    ck = torch.load(run / args.checkpoint, weights_only=False, map_location='cuda')
    if ck['version'] != VERSION or ck['manifest_hash'] != split['manifest_hash']:
        raise ValueError('Checkpoint/data manifest mismatch')
    model = Reconstructor(**ck['config']).cuda()
    model.load_state_dict(ck['model']); model.eval()
    surfaces = args.surfaces or split['configuration'].get('surfaces', False)
    pixel_footprints=args.pixel_footprints or split['configuration'].get('pixel_footprints',False)
    context_pixels=args.context_pixels if args.context_pixels is not None else ck.get('context_pixels')
    if context_pixels is not None and (not np.isfinite(context_pixels) or context_pixels<=0 or not pixel_footprints):
        ap.error('--context-pixels requires a positive size and pixel footprints')
    rows = split[args.split]
    if args.manifest_override:
        validation = {r['clip'] for r in split['validation']}
        candidates = dict(zip(('train','validation','test'), load_manifest(args.manifest_override, validation)))
        replacement = candidates[args.split]
        key = lambda r:(r['clip'], r['frame'], r.get('near', False))
        if sorted(map(key, replacement)) != sorted(map(key, rows)):
            raise ValueError('Source A/B requires identical target windows and split')
        rows = replacement
    if not rows:
        raise ValueError('Empty evaluation split')
    before, after = [], []
    # Cache immutable raw inputs, never network outputs. Both methods use identical
    # source/target data; all weights are frozen and no target view becomes an input.
    episodes = {}
    result = {'version': VERSION, 'step': ck['step'], 'split': args.split,
              'note': 'Sensor-supported RGB/edge/ownership checks; not full silhouettes or orbit ground truth.',
              'surfaces': surfaces,
              'pixel_footprints':pixel_footprints,
              'context_pixels':context_pixels,
              'manifest_override': args.manifest_override,
              'baseline': evaluate(model, rows, 'cuda', baseline=True, cases=before, surfaces=surfaces, episode_cache=episodes,pixel_footprints=pixel_footprints,context_pixels=context_pixels),
              'shared': evaluate(model, rows, 'cuda', cases=after, surfaces=surfaces, episode_cache=episodes,pixel_footprints=pixel_footprints,context_pixels=context_pixels), 'clips': []}
    result['source_motion_policies']=sorted({raw.get('motion_code_hash','legacy') for raw in episodes.values()})
    (out / 'cases.json').write_text(json.dumps({'baseline': before, 'shared': after}, indent=2), encoding='utf-8')
    with torch.no_grad():
        for row in rows:
            raw = episodes[(row['path'], surfaces,pixel_footprints,context_pixels)]; episode = to_device(raw, 'cuda')
            cam = max(range(len(raw['targets'])), key=lambda k: int((raw['targets'][k]['kind'] == 2).sum()))
            target = target_to_device(raw['targets'][cam], 'cuda')
            panels = [raw['targets'][cam]['rgb'].numpy()]
            for baseline in (True, False):
                g = model(episode, baseline=baseline)
                rgb, _, _, _ = render(g, episode, target)
                panels.append((rgb.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))
            h, w = panels[0].shape[:2]
            image = Image.new('RGB', (w * 3, h + 24), '#20232a')
            draw = ImageDraw.Draw(image)
            for k, (panel, title) in enumerate(zip(panels, ['Logged RGB', 'Sensor scaffold', 'Shared prediction'])):
                image.paste(Image.fromarray(panel), (k * w, 24))
                draw.text((k * w + 5, 5), title, fill='white')
            name = f'{row["clip"]}-{row["frame"]:04d}{"-near" if row.get("near") else ""}-cam{cam}.jpg'
            image.save(out / name, quality=93)
            result['clips'].append({'clip': row['clip'], 'frame': row['frame'], 'cam': cam, 'image': name})
    (out / 'metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'clips'}, indent=2))


if __name__ == '__main__':
    main()
