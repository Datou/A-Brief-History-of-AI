"""Render truth / Gaussian coarse / generated strips for the 8-frame proxy checkpoint."""
import argparse, json, sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

ROOT = Path(__file__).resolve().parent.parents[2]
sys.path.insert(0, str(ROOT / 'capstone/reality-view/unified'))
sys.path.insert(0, str(ROOT / 'capstone/reality-view/evaluation'))
from causal_video import Painter, sample
from train_clean8_proxy import load_cache, to_gpu

ap = argparse.ArgumentParser(); ap.add_argument('--run', required=True); ap.add_argument('--val-cache', required=True)
ap.add_argument('--out', required=True); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--residual-weight', type=float, default=.5)
a = ap.parse_args(); run = Path(a.run); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
ck = torch.load(run / 'best.pt', map_location='cuda', weights_only=False)
model = Painter(context_dim=302, width=ck['config']['width']).cuda().eval(); model.load_state_dict(ck['model'])
val, _ = load_cache(a.val_cache)
font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 17)
summary = []
with torch.no_grad():
    for rec in val:
        cond, target, kind = to_gpu(rec); pred = sample(model, cond, seed=a.seed, residual_weight=a.residual_weight)
        truth = rec['target']; coarse = rec['condition']['coarse'][0]; gen = pred[0].cpu()
        t, c, g = (float((truth - x).abs().mean()) for x in (truth, coarse, gen))
        entry = dict(clip=rec['meta']['clip'], anchor=rec['meta']['anchor'], coarse_l1=c,
                     generated_l1=g, target_abs_mean=float(truth.abs().mean()), delta=g - c, wins_frame=[
                         bool((gen[i] - truth[i]).abs().mean() < (coarse[i] - truth[i]).abs().mean())
                         for i in range(8)])
        summary.append(entry)
        # three columns = future frame 1, 4, 8; three rows = truth, Gaussian coarse, generated
        idxs = [0, 3, 7]; w, h, gap = 320, 192, 6; sheet = Image.new('RGB', (3 * w + 2 * gap, 3 * h + 28), 'white')
        dr = ImageDraw.Draw(sheet)
        for row, (label, arr) in enumerate([('truth', truth), ('Gaussian coarse', coarse.cpu()), ('generated 31M', gen)]):
            for col, i in enumerate(idxs):
                im = Image.fromarray((arr[i].permute(1, 2, 0).clamp(0, 1).numpy() * 255).round().astype('uint8')).resize((w, h), Image.Resampling.BILINEAR)
                sheet.paste(im, (col * (w + gap), 24 + row * h))
        dr.text((4, 3), f"{rec['meta']['clip']} f{rec['meta']['anchor']} | coarse L1 {c:.4f} -> generated {g:.4f} (delta {g-c:+.4f})", fill='black', font=font)
        name = f"{rec['meta']['clip']}-f{rec['meta']['anchor']}.jpg"
        sheet.save(out / name, quality=92)
(out / 'visual-metrics.json').write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
