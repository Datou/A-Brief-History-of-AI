"""Causal 640x360 reconstruction. This program never reads simulator targets."""
import argparse
import json
import time
import cv2
import numpy as np
from PIL import Image

from geometry640_sensors import WORK, CASES, make_stream
from geometry640_scene import View, background, build_scans
from geometry640_facades import draw_envelopes, envelopes
from geometry640_vehicles import fit_bodies, add_bodies


def save(view, folder, label):
    Image.fromarray(view.image).save(folder / (label+'.png'))
    np.savez_compressed(folder / (label+'.npz'), depth=view.z, owner=view.owner)


def serialize(v):
    return np.asarray(v).tolist()


def reconstruct(name, t, pretrained=True, work=WORK):
    start = time.monotonic()
    stream = make_stream(name, t, work)
    scans, poses = build_scans(stream, name, t, work, pretrained)
    now = scans[-1]
    assert now.t == t and max(s.t for s in scans) == t
    bodies = fit_bodies(scans)
    blocks = envelopes(scans, poses)
    for yaw in (0, -45, 120):
        folder = work / 'results' / f'{name}-f{t}-yaw{yaw}'
        folder.mkdir(parents=True, exist_ok=True)
        view = View(work, yaw)
        interiors = [b for b in blocks if np.all(view.origin[:2] > b[0])
                     and np.all(view.origin[:2] < b[1]) and view.origin[2] < b[2]]
        missing = background(view, scans, poses, interiors)
        if pretrained:
            raw = view.image.copy(), view.owner.copy(), view.z.copy()
            add_bodies(view, bodies)
            save(view, folder, 'open')
            view.image, view.owner, view.z = raw
        draw_envelopes(view, blocks)
        if pretrained:
            layers = (view.image, view.owner, view.z)
            saved = [layer.copy() for layer in layers]
            view.mesh(now.unit*now.range[..., None]+now.origin, now.color, 2,
                      now.dynamic & (now.height > .18) & now.valid_rgb & (now.range > 1))
            save(view, folder, 'observed')
            for layer, values in zip(layers, saved):
                layer[:] = values
        add_bodies(view, bodies)
        label = 'reconstructed' if pretrained else 'without_depth_prior'
        save(view, folder, label)
        if pretrained:
            # Green = fitted vehicles, orange = fitted buildings, purple = road profile.
            mask = np.zeros_like(view.image)
            mask[(view.owner == 1) & missing] = [136, 105, 228]
            mask[view.owner == 8] = [252, 160, 51]
            mask[np.isin(view.owner, (2, 3))] = [23, 217, 162]
            Image.fromarray(mask).save(folder / 'inferred.png')
            info = dict(clip=name, frame=t, yaw=yaw, sensor_frames=[s.t for s in scans],
                        poses=poses, bodies=bodies, buildings=blocks, inside_building=bool(interiors))
            (folder / 'geometry.json').write_text(json.dumps(info, default=serialize, indent=2))
    print(label, name, t, len(bodies), len(blocks), round(time.monotonic()-start, 2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-depth-prior', action='store_true')
    parser.add_argument('--clips', nargs='+', default=list(CASES))
    args = parser.parse_args()
    cv2.setNumThreads(3)
    for name in args.clips:
        for t in reversed(CASES[name]):
            reconstruct(name, t, not args.no_depth_prior)
