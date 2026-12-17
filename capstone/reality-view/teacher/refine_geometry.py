"""Run one sensor-only static geometry refinement from an existing teacher."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import torch
import torch.nn.functional as F
from gsplat import rasterization, rasterization_2dgs, rasterize_to_indices_in_range
from scipy.spatial import cKDTree

from fit import camera_lidar_depth, ray_dirs, trans_mask
from render import load_teacher


def free_space_alpha(logits, ids, pixels, footprint, n_pixels):
    alpha = (logits[ids].sigmoid() * footprint).clamp(max=.999)
    log_t = logits.new_zeros(n_pixels).index_add_(0, pixels, torch.log1p(-alpha))
    return -log_t.expm1()


@torch.no_grad()
def ray_evidence(gs, scene, candidates, sensor_path=False):
    """Find footprints repeatedly in front of measured first returns, with a surface-hit veto."""
    lidar = scene.clip.lidar
    origin = [0, lidar['mountAhead'], lidar['mountHeight']]
    if any(not np.allclose(camera[:3, 3], origin, atol=.001) for camera in scene.c2e):
        raise ValueError('Projected first returns require co-located LiDAR and cameras')
    centers, rotations, scales, opacity, _ = (value[candidates] for value in gs.world(0))
    n = len(candidates)
    front_frames = torch.zeros(n, dtype=torch.int32, device=gs.dev)
    surface_frames = front_frames.clone()
    seen_front = torch.full_like(front_frames, -1)
    seen_surface = seen_front.clone()
    evidence = []
    w, h, k = scene.W, scene.H, scene.K
    for frame, camera in scene.train_views:
        if not sensor_path and frame % 3:
            continue
        view = scene.viewmats[frame, camera]
        reference = camera_lidar_depth(scene.lidar[frame], view, k, w, h)
        valid = reference.isfinite() & (reference < 50)
        _, _, info = rasterization(centers, rotations, scales, opacity, opacity[:, None], view[None], k[None],
                                     w, h, packed=False, near_plane=.2, far_plane=50)
        g, px, _ = rasterize_to_indices_in_range(
            0, 1_000_000, valid.float()[None], info['means2d'], info['conics'], info['opacities'],
            w, h, info['tile_size'], info['isect_offsets'], info['flatten_ids'])
        target = reference.flatten()[px]
        gap = target - info['depths'][0, g]
        margin = .30 + .012 * target
        x, y = (info['means2d'][0, g] - torch.stack((px % w, px // w), -1) - .5).unbind(-1)
        a, b, c = info['conics'][0, g].unbind(-1)
        kernel = (-.5 * (a * x.square() + 2 * b * x * y + c * y.square())).exp()
        visible = kernel * opacity[g] > .04
        surface = g[visible & (gap.abs() < margin)].unique()
        new_surface = surface[seen_surface[surface] != frame]
        surface_frames[new_surface] += 1
        seen_surface[new_surface] = frame
        front = visible & (gap > margin)
        ids = g[front].unique()
        new_front = ids[seen_front[ids] != frame]
        front_frames[new_front] += 1
        seen_front[new_front] = frame
        evidence.append((g[front], px[front], kernel[front]))

    confirmed = (front_frames >= 2) if sensor_path else (front_frames >= 3) & (surface_frames * 4 < front_frames)
    lookup = confirmed.long().cumsum(0) - 1
    rays = []
    for ids, pixels, footprint in evidence:
        keep = confirmed[ids]
        if keep.any():
            unique, compact = pixels[keep].unique(return_inverse=True)
            rays.append((lookup[ids[keep]], compact, footprint[keep], len(unique)))
    return candidates[confirmed], rays


@torch.no_grad()
def surface_anchors(gs, candidates, rng):
    """Fit local tangent planes from accumulated static LiDAR, rejecting edges and sparse patches."""
    if len(candidates) > 180_000:
        take = np.sort(rng.choice(len(candidates), 180_000, replace=False))
        candidates = candidates[torch.as_tensor(take, device=gs.dev)]
    points = gs.lidar_pts.cpu().numpy()
    tree = cKDTree(points)
    center = gs.params['means'][candidates].cpu().numpy()
    distances, neighbors = tree.query(center, k=12, workers=6)
    local = points[neighbors]
    anchors = local.mean(axis=1)
    centered = local - anchors[:, None]
    eigenvalues, axes = np.linalg.eigh(centered.transpose(0, 2, 1) @ centered / local.shape[1])
    normals = axes[:, :, 0]
    gap = np.abs(((center - anchors) * normals).sum(-1))
    planar = (distances[:, -1] < .58) & (eigenvalues[:, 0] < .12 * eigenvalues[:, 1])
    valid = planar & (eigenvalues[:, 1] > .001) & (gap < .16)
    values = np.column_stack((anchors[valid], normals[valid], np.maximum(.018, 2 * np.sqrt(eigenvalues[valid, 0].clip(0)))))
    return candidates[torch.as_tensor(valid, device=gs.dev)], torch.as_tensor(values, device=gs.dev)


def surface_penalty(means, quats, log_scales, planes):
    anchors, normals, thickness = planes.split((3, 3, 1), dim=-1)
    w, xyz = F.normalize(quats, dim=-1).split((1, 3), dim=-1)
    cross = torch.cross(-xyz, normals, dim=-1)
    local_normal = normals + 2 * (w * cross + torch.cross(-xyz, cross, dim=-1))
    normal_scale = (log_scales.exp() * local_normal).norm(dim=-1)
    point_plane = ((means - anchors) * normals).sum(-1)
    align = F.smooth_l1_loss(point_plane, torch.zeros_like(point_plane), beta=.03)
    thin = F.relu(normal_scale - thickness[:, 0]).mean()
    return align + thin


def ground_surfel_loss(gs, scene, frame, view, ground_world, scales):
    """Measure perspective-correct ground surfels at direct LiDAR ground returns."""
    centers, quats, opacity, colors = ground_world
    points = scene.lidar[frame]
    cells = ((points[:, :2] - gs.glo) / gs.gcell).floor().long()
    cells = torch.minimum(cells.clamp_min(0), cells.new_tensor(gs.gmap.shape) - 1)
    road_return = (points[:, 2] - gs.gmap[cells[:, 0], cells[:, 1]]).abs() < .08
    width, height, k = scene.W // 2, scene.H // 2, scene.K.clone()
    k[:2] *= .5
    depth = camera_lidar_depth(points, view, k, width, height)
    ground_depth = camera_lidar_depth(points[road_return], view, k, width, height)
    valid = ground_depth.isfinite() & (ground_depth < 35) & (depth == ground_depth)
    render, alpha, _, _, distortion, _, _ = rasterization_2dgs(
        centers, quats, scales, opacity, colors[None], view[None], k[None], width, height,
        near_plane=.2, far_plane=50, render_mode='RGB+ED', distloss=True)
    target = ground_depth[valid]
    expected = render[0, ..., 3][valid]
    coverage = alpha[0, ..., 0][valid]
    error = coverage.detach() * (expected - target).abs() / target + .08 * (1 - coverage)
    spread = distortion[0, ..., 0][valid] / target.square()
    return (error + spread).sum() / valid.sum().clamp_min(1)


def refine(clip, source, output, mode, steps, seed, ground_surfels, road_marking_weight=1, free_space_range=3.5,
           sensor_path=False):
    original, destination = clip / source, clip / output
    if destination.exists():
        raise FileExistsError(destination)
    gs, scene = load_teacher(clip, name=source)
    prior = json.loads((original / 'metrics.json').read_text(encoding='utf-8'))
    if prior['n_moving_tracks'] != len(scene.tracks):
        raise ValueError('Source checkpoint does not match the logged dynamic track list')
    p = gs.params
    static = (p['owner'] < 0) & (p['ground'] <= .5)
    rng = np.random.default_rng(seed)
    if mode == 'free-space':
        eligible = static & (gs.support < .45) & (p['opacities'].sigmoid() > .12)
        if sensor_path:
            centers = scene.c2w[:, 0, :3, 3].cpu().numpy()
            distances = cKDTree(centers).query(p['means'].cpu().numpy(), workers=6)[0]
            near_sensor = torch.from_numpy(distances < .8).to(gs.dev)
            eligible = static & near_sensor & (p['opacities'].sigmoid() > .12)
        chosen, rays = ray_evidence(gs, scene, eligible.nonzero().flatten(), sensor_path)
        keys = ('opacities',)
    else:
        eligible = static & (gs.support > .35) & (gs.obs_count >= 3) & (p['opacities'].sigmoid() > .12)
        chosen, planes = surface_anchors(gs, eligible.nonzero().flatten(), rng)
        keys = ('means', 'quats', 'scales')
    print(f'{mode}: {int(eligible.sum())} eligible, {len(chosen)} selected', flush=True)
    if not len(chosen):
        raise ValueError(f'No static Gaussians with sufficient {mode} evidence')
    if mode == 'free-space':
        print(f'{mode}: {len(rays)} training views with confirmed first-return violations', flush=True)

    base = {key: p[key][chosen].detach().clone() for key in keys}
    deltas = {key: torch.nn.Parameter(torch.zeros_like(base[key])) for key in keys}
    optimizer = torch.optim.Adam(deltas.values(), lr=.02)
    if ground_surfels:
        ground = (p['owner'] < 0) & (p['ground'] > .5)
        selected = ground & (gs.support > .55) & (gs.obs_count >= 3) & (p['opacities'].sigmoid() > .20)
        selected &= p['scales'][:, :2].amax(-1).exp() > .085
        ground_ids = selected.nonzero().flatten()
        if not len(ground_ids):
            raise ValueError('No supported ground footprints for 2DGS supervision')
        with torch.no_grad():
            gc, gq, ground_scales, go, grgb = (value[ground] for value in gs.world(0))
        ground_world = (gc, gq, go, grgb)
        ground_slots = selected[ground].nonzero().flatten()
        ground_base = p['scales'][ground_ids, :2].detach().clone()
        ground_delta = torch.nn.Parameter(torch.zeros_like(ground_base))
        optimizer.add_param_group({'params': [ground_delta]})
        if road_marking_weight > 1:
            ground_colors = p['colors'][ground_ids].detach().clone()
            color_delta = torch.nn.Parameter(torch.zeros_like(ground_colors))
            optimizer.add_param_group({'params': [color_delta]})
        print(f'surface: {len(ground_ids)} supported ground footprints for 2DGS supervision', flush=True)
    limits = {'means': .12, 'quats': .50, 'scales': .55, 'opacities': free_space_range}
    transients = [torch.from_numpy(value).to(gs.dev) for value in scene.transient_points()]
    w, h, k = scene.W, scene.H, scene.K
    for step in range(steps):
        frame, camera = scene.train_views[rng.integers(len(scene.train_views))]
        view, c2w = scene.viewmats[frame, camera], scene.c2w[frame, camera]
        with torch.no_grad():
            centers, quats, scales, opacity, colors = gs.world(frame)
            sky = gs.sky(ray_dirs(c2w, k, w, h))
            target = scene.images[frame, camera].float() / 255
            mask = trans_mask(transients[frame], view, k, w, h)
        change = {key: base[key] + limits[key] * deltas[key].tanh() for key in keys}
        if mode == 'free-space':
            opacity = opacity.index_copy(0, chosen, change['opacities'].sigmoid())
            regularizer = free_space_alpha(change['opacities'], *rays[rng.integers(len(rays))]).mean()
            geom_weight = .025
        else:
            centers = centers.index_copy(0, chosen, change['means'])
            quats = quats.index_copy(0, chosen, F.normalize(change['quats'], dim=-1))
            scales = scales.index_copy(0, chosen, change['scales'].exp())
            regularizer = surface_penalty(change['means'], change['quats'], change['scales'], planes)
            geom_weight = .12
            if ground_surfels:
                planar_scale = (ground_base + .14 * ground_delta.tanh()).exp()
                footprints = torch.cat((planar_scale, torch.full_like(planar_scale[:, :1], .003)), dim=-1)
                scales = scales.index_copy(0, ground_ids, footprints)
                if road_marking_weight > 1:
                    colors = colors.index_copy(0, ground_ids, (ground_colors + color_delta.tanh()).sigmoid())
                if step % 2 == 0:
                    surfel_scales = ground_scales.index_copy(0, ground_slots, footprints)
                    ground_fit = ground_surfel_loss(gs, scene, frame, view, ground_world, surfel_scales)
                    regularizer = regularizer + .5 * ground_fit
        features = colors
        if road_marking_weight > 1:
            features = torch.cat((colors, ground.float()[:, None]), dim=-1)
        image, alpha, _ = rasterization(centers, quats, scales, opacity, features, view[None], k[None], w, h,
                                        packed=False, near_plane=.2, far_plane=300)
        error = (image[0, ..., :3] + (1 - alpha[0]) * sky - target).abs().mean(-1)
        if road_marking_weight > 1:
            luma = target.mean(-1)
            contrast = luma - .5 * (luma.roll(3, 1) + luma.roll(-3, 1))
            marking = (luma > .6) & ((target.amax(-1) - target.amin(-1)) < .16) & (contrast > .08)
            marking[:h // 2] = False
            weights = 1 + (road_marking_weight - 1) * marking * image[0, ..., 3].detach()
            error = error * weights / weights.mean()
        photo = error.mean() if mask is None else (error * (1 - mask)).sum() / (1 - mask).sum().clamp_min(1)
        drift = sum(delta.tanh().square().mean() for delta in deltas.values())
        if ground_surfels:
            drift = drift + ground_delta.tanh().square().mean()
            if road_marking_weight > 1:
                drift = drift + color_delta.tanh().square().mean()
        loss = photo + geom_weight * regularizer + .002 * drift
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 100 == 0 or step + 1 == steps:
            print(f'{step + 1}/{steps}: RGB={photo.item():.5f} geometry={regularizer.item():.5f}', flush=True)

    ck = torch.load(original / 'gaussians.pt', map_location='cpu', weights_only=True)
    summary = dict(source=source, mode=mode, steps=steps, seed=seed, updated=len(chosen),
                   fields=keys, n_moving_tracks=len(scene.tracks), free_space_range=free_space_range,
                   sensor_path=sensor_path)
    for key in keys:
        values = (base[key] + limits[key] * deltas[key].detach().tanh()).cpu()
        if not torch.isfinite(values).all():
            raise ValueError(f'Non-finite {key} in candidate')
        ck[key][chosen.cpu()] = values.to(ck[key].dtype)
    if ground_surfels:
        values = (ground_base + .14 * ground_delta.detach().tanh()).cpu()
        if not torch.isfinite(values).all():
            raise ValueError('Non-finite ground footprints in candidate')
        ck['scales'][ground_ids.cpu(), :2] = values.to(ck['scales'].dtype)
        summary['ground_footprints'] = len(ground_ids)
        if road_marking_weight > 1:
            values = (ground_colors + color_delta.detach().tanh()).cpu()
            if not torch.isfinite(values).all():
                raise ValueError('Non-finite ground colors in candidate')
            ck['colors'][ground_ids.cpu()] = values.to(ck['colors'].dtype)
            summary['road_marking_weight'] = road_marking_weight
    destination.mkdir()
    torch.save(ck, destination / 'gaussians.pt')
    shutil.copyfile(original / 'sky.pt', destination / 'sky.pt')
    (destination / 'geometry_refinement.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    metadata = dict(class_aware=scene.class_aware, track_ids=[t['id'] for t in scene.tracks],
                    n_moving_tracks=len(scene.tracks), n_gaussians=len(ck['owner']), source=source)
    (destination / 'metrics.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('clip', type=Path)
    parser.add_argument('--source', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--mode', choices=('free-space', 'surface'), required=True)
    parser.add_argument('--steps', type=int, default=600)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--ground-surfels', action='store_true', help='Add 2DGS LiDAR supervision to ground footprints')
    parser.add_argument('--road-marking-weight', type=float, default=1,
                        help='Additional photometric weight on bright neutral ground markings')
    parser.add_argument('--free-space-range', type=float, default=3.5,
                        help='Bounded logit change for first-return-confirmed static opacity')
    parser.add_argument('--sensor-path', action='store_true',
                        help='Limit candidates to 0.8 m of logged sensor centers and require two free-space frames')
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('--steps must be positive')
    if args.ground_surfels and args.mode != 'surface':
        parser.error('--ground-surfels requires --mode surface')
    if not np.isfinite(args.road_marking_weight) or args.road_marking_weight < 1:
        parser.error('--road-marking-weight must be finite and at least 1')
    if args.road_marking_weight > 1 and not args.ground_surfels:
        parser.error('--road-marking-weight requires --ground-surfels')
    if not np.isfinite(args.free_space_range) or args.free_space_range <= 0:
        parser.error('--free-space-range must be finite and positive')
    if args.sensor_path and args.mode != 'free-space':
        parser.error('--sensor-path requires --mode free-space')
    refine(args.clip, args.source, args.output, args.mode, args.steps, args.seed, args.ground_surfels,
           args.road_marking_weight, args.free_space_range, args.sensor_path)


if __name__ == '__main__':
    main()
