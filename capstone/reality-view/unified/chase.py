"""Default Reality View camera and sparse, measured novel-view diagnostics.

Held-out target sensors are evaluation-only. Their reprojection is NOT a novel
RGB ground truth or a complete silhouette, and cannot certify unseen surfaces.
"""
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from data import Clip
from model import render


def camera():
    pitch, distance = .48, 20.
    position = np.array([0., -math.cos(pitch) * distance, math.sin(pitch) * distance + .7])
    look = np.array([0., 5., .7])
    forward = (look - position) / np.linalg.norm(look - position)
    right = np.cross(forward, [0., 0., 1.]); right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    c2e = np.eye(4, dtype=np.float32)
    c2e[:3, :3] = np.stack([right, down, forward], axis=1)
    c2e[:3, 3] = position
    width, height = 640, 360
    focal = height / 2 / math.tan(math.radians(52) / 2)
    K = np.array([[focal, 0., width / 2], [0., focal, height / 2], [0., 0., 1.]], np.float32)
    return c2e, K, dict(position_ego_m=position.tolist(), look_ego_m=look.tolist(),
                        control_pitch=pitch, distance=distance, fov_y=52, width=width, height=height)


def target(raw):
    """Reproject only finite held-out returns; no depth dilation or box filling."""
    c2e, K, spec = camera()
    front = np.vstack([Clip(raw['clip']).calib[0]['c2e'], [0., 0., 0., 1.]])
    ego_to_world = np.linalg.inv(raw['targets'][0]['view'].numpy()) @ np.linalg.inv(front)
    view = np.linalg.inv(ego_to_world @ c2e).astype(np.float32)
    points, kinds = [], []
    source_K = raw['K'].numpy()
    for observed in raw['targets']:
        depth = observed['depth'].numpy()
        y, x = np.nonzero(np.isfinite(depth))
        # The cache assigned depths using integer pixels. Half-pixel backprojection
        # is an approximation; metrics are sparse diagnostics, not exact geometry GT.
        rays = np.stack([x + .5, y + .5, np.ones(len(x))], axis=1) @ np.linalg.inv(source_K).T
        local = rays * depth[y, x, None]
        pose = np.linalg.inv(observed['view'].numpy())
        points.append(local @ pose[:3, :3].T + pose[:3, 3])
        kinds.append(observed['kind'].numpy()[y, x])
    world = np.concatenate(points); kind = np.concatenate(kinds)
    p = world @ view[:3, :3].T + view[:3, 3]
    projected = p @ K.T
    uv = projected[:, :2] / np.maximum(projected[:, 2:], 1e-6)
    valid = (p[:, 2] > .2) & (p[:, 2] < 100) & (uv[:, 0] >= 0) & (uv[:, 0] < 640) & (uv[:, 1] >= 0) & (uv[:, 1] < 360)
    ids = np.flatnonzero(valid)
    ids = ids[np.argsort(p[ids, 2], kind='stable')]
    pixel = uv[ids, 1].astype(int) * 640 + uv[ids, 0].astype(int)
    _, first = np.unique(pixel, return_index=True)
    ids = ids[first]
    u, v = uv[ids].astype(int).T
    depth = np.full((360, 640), np.inf, np.float32)
    labels = np.zeros((360, 640), np.int64)
    depth[v, u] = p[ids, 2]; labels[v, u] = kind[ids]
    return dict(view=torch.from_numpy(view), depth=torch.from_numpy(depth), kind=torch.from_numpy(labels),
                K=torch.from_numpy(K)), spec


def predict(gaussians, episode, destination):
    special = dict(episode, K=destination['K'].to(episode['K'].device), width=640, height=360)
    return render(gaussians, special, {'view': destination['view'].to(episode['K'].device)})


def metrics(prediction, destination):
    """Class-balanced diagnostics on reprojected returns, not full-view recall.

    Sparse target z-buffer does not establish true novel-view visibility. Rendered
    opacity in front of a return may be a valid occluder. Keep that ambiguity
    separate rather than declaring it a free-space violation or fitting it away.
    """
    _, depth, alpha, ownership = [x.detach().cpu() for x in prediction]
    measured, kind = destination['depth'], destination['kind']
    result = {}
    for cls, name in ((1, 'ground'), (2, 'vehicle'), (3, 'motorcycle'), (4, 'pedestrian')):
        mask = measured.isfinite() & (kind == cls)
        if not mask.any():
            continue
        n = int(mask.sum())
        relative = ((depth[mask] - measured[mask]) / measured[mask].clamp_min(1)).abs()
        result[name] = dict(points=n, opacity=float(alpha[mask].mean()),
                            class_opacity=float(ownership[..., cls - 1][mask].mean()),
                            relative_depth_l1=float(relative.mean()),
                            possible_front_occlusion=float(((depth[mask] < measured[mask] - .3) & (alpha[mask] > .5)).float().mean()))
    return result


def save_images(directory, prediction, destination):
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    rgb, depth, alpha, ownership = [x.detach().cpu().numpy() for x in prediction]
    Image.fromarray((rgb.clip(0, 1) * 255).astype(np.uint8)).save(directory / 'rgb.png')
    Image.fromarray((alpha.clip(0, 1) * 255).astype(np.uint8)).save(directory / 'alpha.png')
    palette = np.array([[0, 0, 0], [180, 180, 180], [255, 125, 40], [180, 80, 240], [40, 200, 220]], np.uint8)
    Image.fromarray(palette[destination['kind'].numpy()]).save(directory / 'measured-support.png')
    np.save(directory / 'depth-m.npy', depth)
    # Raw RGB/alpha remain available, including holes; no ego mesh or hole filling.
