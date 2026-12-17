"""Contact sheet of logged RGB crops for acquisition QA (no generated pixels)."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps


def crop_for(path, frame, identity):
    idx = json.loads((path / 'index.json').read_text())
    cov = json.loads((path / '_coverage.json').read_text())
    fr = cov['frames'][frame]
    obj = next(o for o in fr['vehicles'] if o['id'] == identity)
    ego = fr['ego']; h = ego['heading']; a = obj['heading']
    p = np.array([[x * obj['width'] / 2, z * obj['depth'] / 2, y * obj['height']]
                  for x in (-1, 1) for z in (-1, 1) for y in (0, 1)])
    wx = obj['x'] + p[:, 0] * np.cos(a) + p[:, 1] * np.sin(a) - ego['x']
    wz = obj['z'] + p[:, 0] * np.sin(a) - p[:, 1] * np.cos(a) - ego['z']
    xyz = np.stack([wx * np.cos(h) + wz * np.sin(h), wx * np.sin(h) - wz * np.cos(h), p[:, 2]], 1)
    choices = []
    for ci, cal in enumerate(idx['calib']):
        inv = np.linalg.inv(np.vstack([cal['c2e'], [0, 0, 0, 1]]))
        pc = xyz @ inv[:3, :3].T + inv[:3, 3]
        if pc[:, 2].min() < .3: continue
        f = cal['h'] / 2 / np.tan(np.radians(cal['fovY']) / 2)
        uv = pc[:, :2] / pc[:, 2:] * f + [cal['w'] / 2, cal['h'] / 2]
        lo = np.maximum(uv.min(0) - 5, 0); hi = np.minimum(uv.max(0) + 5, [cal['w'], cal['h']])
        area = float(np.maximum(hi - lo, 0).prod())
        if area > 0: choices.append((area, ci, (*lo, *hi)))
    if not choices: return None
    _, ci, box = max(choices)
    return Image.open(path / idx['frames'][frame]['imgs'][ci]).convert('RGB').crop(box)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('clip'); ap.add_argument('--out', required=True)
    a = ap.parse_args(); path = Path(a.clip)
    cov = json.loads((path / '_coverage.json').read_text())
    models = cov['catalog']['policy']['models']
    sheet = Image.new('RGB', (1000, len(models) * 210), '#20232b')
    draw = ImageDraw.Draw(sheet)
    for i, model in enumerate(models):
        center = (i + .5) * (len(cov['frames']) / len(models))
        for j, offset in enumerate((-35, -10, 10, 35)):
            frame = int(np.clip(center + offset, 0, len(cov['frames']) - 1))
            crop = crop_for(path, frame, f'coverage-{i}')
            if crop:
                crop = ImageOps.contain(crop, (240, 170))
                sheet.paste(crop, (j * 250 + (240 - crop.width) // 2, i * 210 + 24))
            draw.text((j * 250 + 5, i * 210 + 5), f'{model}  f{frame}', fill='white')
    sheet.save(a.out)


if __name__ == '__main__': main()
