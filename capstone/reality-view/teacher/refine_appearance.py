"""Refine static Gaussian colors from logged cameras, starting from a fitted teacher."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import torch
from gsplat import rasterization
from scipy.spatial import cKDTree

from fit import ray_dirs, trans_mask
from render import load_teacher


@torch.no_grad()
def camera_anchors(gs, scene, indices, transients):
    """Fuse nearby, depth-consistent RGB at each candidate's projected center."""
    means = gs.world(0)[0][indices]
    dynamic = (gs.params['owner'] >= 0).float()[:, None]
    count = means.new_zeros(len(means))
    weight, squares = count.clone(), count.clone()
    total = torch.zeros_like(means)
    width, height, intrinsics = scene.W, scene.H, scene.K
    for frame, camera in scene.train_views:
        view = scene.viewmats[frame, camera]
        points = means @ view[:3, :3].T + view[:3, 3]
        z = points[:, 2]
        uv = points[:, :2] / z.clamp_min(0.5)[:, None] @ intrinsics[:2, :2].T + intrinsics[:2, 2]
        u, v = uv[:, 0].floor().long(), uv[:, 1].floor().long()
        inside = ((z > 1) & (z < 25) & (u >= 1) & (u < width - 1) & (v >= 1) & (v < height - 1))
        ids = inside.nonzero().flatten()
        if not len(ids):
            continue
        centers, rotations, scales, opacity, _ = gs.world(frame)
        out, alpha, _ = rasterization(centers, rotations, scales, opacity, dynamic, view[None], intrinsics[None],
                                       width, height, render_mode='RGB+ED', near_plane=0.2, far_plane=300.0,
                                       packed=False)
        x, y = u[ids], v[ids]
        moving, depth = out[0, y, x].unbind(-1)
        transient = trans_mask(transients[frame], view, intrinsics, width, height)
        visible = ((alpha[0, y, x, 0] > 0.8) & (moving < 0.05)
                   & ((depth - z[ids]).abs() < 0.15 + 0.02 * z[ids]))
        if transient is not None:
            visible &= transient[y, x] < 0.5
        ids = ids[visible]
        w = (4 / z[ids]).clamp(max=1).square()
        rgb = scene.images[frame, camera, v[ids], u[ids]].float() / 255
        count[ids] += 1
        weight[ids] += w
        total[ids] += w[:, None] * rgb
        squares[ids] += w * rgb.square().mean(-1)
    avg = total / weight.clamp_min(1e-6)[:, None]
    std = (squares / weight.clamp_min(1e-6) - avg.square().mean(-1)).clamp_min(0).sqrt()
    return avg, (count >= 3) & (weight >= 0.4) & (std < 0.10)


def surface_anchors(gs, means, rgb, ground, candidates, use_surface):
    """Accept a local wall color only where supported neighbors agree on a surface."""
    p = gs.params
    trusted = ((p['owner'] < 0) & ~ground & (gs.support > 0.5)
               & (gs.obs_count >= 3) & (p['opacities'].sigmoid() > 0.4))
    xyz = means[trusted].cpu().numpy()
    found, target = np.zeros(len(candidates), dtype=bool), np.zeros((len(candidates), 3), dtype=np.float32)
    if len(xyz) < 12 or not use_surface.any():
        return torch.from_numpy(target).to(gs.dev), torch.from_numpy(found).to(gs.dev)
    lookup = use_surface.nonzero().flatten().cpu().numpy()
    points = means[candidates[use_surface]].cpu().numpy()
    distances, neighbors = cKDTree(xyz).query(points, k=12)
    local = xyz[neighbors]
    centered = local - local.mean(axis=1, keepdims=True)
    values, axes = np.linalg.eigh(centered.transpose(0, 2, 1) @ centered / local.shape[1])
    plane_gap = np.abs(((points - local.mean(axis=1)) * axes[:, :, 0]).sum(axis=-1))
    colors = rgb[trusted].cpu().numpy()[neighbors]
    agreed = ((distances[:, -1] < 0.50) & (plane_gap < 0.24)
              & (values[:, 0] < 0.25 * values[:, 1]) & (values[:, 1] > 0.0004)
              & (colors.std(axis=1).max(axis=-1) < 0.06))
    found[lookup] = agreed
    target[lookup] = np.median(colors, axis=1)
    return torch.from_numpy(target).to(gs.dev), torch.from_numpy(found).to(gs.dev)


def refine(clip, source, output, *, steps, class_aware, seed, surface_chroma):
    out_dir = clip / output
    if out_dir.exists():
        raise FileExistsError(out_dir)
    gs, scene = load_teacher(clip, name=source, class_aware=class_aware)
    folder = clip / source
    previous = json.loads((folder / 'metrics.json').read_text(encoding='utf-8'))
    static = gs.params['owner'] < 0
    if previous['n_moving_tracks'] != len(scene.tracks):
        raise ValueError('Track count differs from the source checkpoint')
    base = gs.params['colors'].detach()
    rgb = base.sigmoid()
    means = gs.world(0)[0]
    ij = ((means[:, :2] - gs.glo) / gs.gcell).long().clamp_min(0)
    ij = torch.minimum(ij, torch.tensor(gs.gmap.shape, device=gs.dev) - 1)
    ground = (means[:, 2] - gs.gmap[ij[:, 0], ij[:, 1]]).abs() < 0.12
    spread = rgb.amax(-1) - rgb.amin(-1)
    white = static & ground & (rgb.mean(-1) > 0.55) & (spread < 0.20)
    chroma = static & ~ground & (gs.support < 0.15) & (gs.params['opacities'].sigmoid() > 0.65) & (spread > 0.14)
    candidates = (white | chroma).nonzero().flatten()
    print(f'Candidates: {int(white.sum())} ground, {int(chroma.sum())} chroma', flush=True)
    transient = [torch.from_numpy(points).to(gs.dev) for points in scene.transient_points()]
    anchors, consistent = camera_anchors(gs, scene, candidates, transient)
    inferred = torch.zeros_like(consistent)
    if surface_chroma:
        surface, inferred = surface_anchors(gs, means, rgb, ground, candidates, chroma[candidates] & ~consistent)
        anchors[inferred] = surface[inferred]
    old = rgb[candidates]
    anchor_spread = anchors.amax(-1) - anchors.amin(-1)
    select = (consistent | inferred) & (
        (white[candidates] & ((old.mean(-1) - anchors.mean(-1)) > 0.12))
        | (chroma[candidates] & ((spread[candidates] - anchor_spread) > 0.06)
           & ((old - anchors).abs().mean(-1) > 0.06))
    )
    indices, anchors = candidates[select], anchors[select]
    n_ground = int(white[indices].sum())
    surface_count = int((select & inferred).sum())
    print(f'Anchored: {n_ground} ground, {len(indices) - n_ground} chroma ({surface_count} from nearby surface)', flush=True)
    if not len(indices):
        raise ValueError('No candidates with consistent camera evidence')
    colors = torch.nn.Parameter(base[indices].clone())
    adam = torch.optim.Adam([colors], lr=0.025)
    rng = np.random.default_rng(seed)
    width, height, intrinsics = scene.W, scene.H, scene.K
    for step in range(steps):
        frame, camera = scene.train_views[rng.integers(len(scene.train_views))]
        view, c2w = scene.viewmats[frame, camera], scene.c2w[frame, camera]
        with torch.no_grad():
            centers, rotations, scales, opacity, _ = gs.world(frame)
            sky = gs.sky(ray_dirs(c2w, intrinsics, width, height))
            mask = trans_mask(transient[frame], view, intrinsics, width, height)
            target = scene.images[frame, camera].float() / 255
        chosen = colors.sigmoid()
        image, alpha, _ = rasterization(centers, rotations, scales, opacity, rgb.index_copy(0, indices, chosen),
                                        view[None], intrinsics[None], width, height, near_plane=0.2,
                                        far_plane=300.0, packed=False)
        image = image[0] + (1 - alpha[0]) * sky
        error = (image - target).abs().mean(-1)
        if mask is None:
            photo = error.mean()
        else:
            valid = 1 - mask
            photo = (error * valid).sum() / valid.sum().clamp_min(1)
        prior = (chosen - anchors).abs().mean()
        loss = photo + 0.25 * prior
        adam.zero_grad(set_to_none=True)
        loss.backward()
        adam.step()
        if step % 100 == 0 or step + 1 == steps:
            print(f'{step + 1}/{steps}: photometric={photo.item():.5f} color prior={prior.item():.5f}', flush=True)

    checkpoint = torch.load(folder / 'gaussians.pt', map_location='cpu', weights_only=True)
    checkpoint['colors'][indices.cpu()] = colors.detach().cpu().to(checkpoint['colors'].dtype)
    out_dir.mkdir()
    torch.save(checkpoint, out_dir / 'gaussians.pt')
    shutil.copyfile(folder / 'sky.pt', out_dir / 'sky.pt')
    report = dict(source=source, steps=steps, seed=seed, class_aware=class_aware,
                  anchored_ground=n_ground, anchored_chroma=len(indices) - n_ground,
                  surface_chroma=surface_chroma, surface_chroma_count=surface_count)
    (out_dir / 'refinement.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    metadata = dict(class_aware=scene.class_aware, track_ids=[t['id'] for t in scene.tracks],
                    n_moving_tracks=len(scene.tracks), n_gaussians=len(checkpoint['owner']), source=source)
    (out_dir / 'metrics.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('clip', type=Path)
    parser.add_argument('--source', default='teacher')
    parser.add_argument('--output', required=True)
    parser.add_argument('--steps', type=int, default=600)
    parser.add_argument('--class-aware', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--surface-chroma', action='store_true', help='Try local surface color for unobserved chroma candidates')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('--steps must be positive')
    refine(args.clip, args.source, args.output, steps=args.steps, class_aware=args.class_aware, seed=args.seed,
           surface_chroma=args.surface_chroma)


if __name__ == '__main__':
    main()
