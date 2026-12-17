"""Refine one vehicle, motorcycle or pedestrian body using its logged camera crops."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import torch
import torch.nn.functional as F
from gsplat import rasterization

from fit import quat_mul, ray_dirs, trans_mask
from render import load_teacher


@torch.no_grad()
def views_for_vehicle(gs, scene, track, ids, protect_actor_mask=False):
    """Pick paired crops from the original teacher's visible support."""
    indicator = (gs.params['owner'] == track).float()[:, None]
    w, h, k = scene.W, scene.H, scene.K
    transients = [torch.from_numpy(points).to(gs.dev) for points in scene.transient_points()]
    records = {}
    frames = scene.tracks[track]['frames']
    for frame, camera in scene.views:
        if not frames[0] <= frame <= frames[-1]:
            continue
        view, c2w = scene.viewmats[frame, camera], scene.c2w[frame, camera]
        points = gs.world(frame)[0][ids] @ view[:3, :3].T + view[:3, 3]
        depth = points[:, 2]
        uv = points[:, :2] / depth.clamp_min(.5)[:, None] @ k[:2, :2].T + k[:2, 2]
        in_view = ((depth > .5) & (uv[:, 0] >= 0) & (uv[:, 0] < w)
                   & (uv[:, 1] >= 0) & (uv[:, 1] < h))
        if int(in_view.sum()) < 20:
            continue
        rgb, _, _, _ = gs.render(frame, view, k, w, h, c2w, extra=indicator)
        mass = rgb[..., 3]
        y, x = (mass > .08).nonzero().unbind(-1)
        if len(x) < 100 or mass.max() < .45:
            continue
        x0, x1 = max(0, int(x.min()) - 12), min(w, int(x.max()) + 13)
        y0, y1 = max(0, int(y.min()) - 12), min(h, int(y.max()) + 13)
        crop = (slice(y0, y1), slice(x0, x1))
        local_k = k.clone()
        local_k[:2, 2] -= k.new_tensor([x0, y0])
        mask = trans_mask(transients[frame], view, k, w, h)
        valid = (1 - mask[crop]) if mask is not None else torch.ones_like(mass[crop])
        masked_core = (mass[crop] > .30) & (valid < .5)
        if protect_actor_mask:
            valid = torch.where(mass[crop] > .08, torch.ones_like(valid), valid)
        target = scene.images[frame, camera][crop].float() / 255
        support = F.max_pool2d(mass[crop][None, None], 11, 1, 5)[0, 0]
        weight = (.15 + .85 * support) * valid
        records[frame, camera] = dict(view=view, k=local_k, size=(x1 - x0, y1 - y0), target=target,
                                      weight=weight, core=mass[crop] > .30, masked_core_pixels=int(masked_core.sum()),
                                      outside=(support < .03) & (valid > .5),
                                      sky=gs.sky(ray_dirs(c2w, local_k, x1 - x0, y1 - y0)))
    return records


def edge_error(rgb, target, weight):
    dx = (rgb[:, 1:] - rgb[:, :-1]) - (target[:, 1:] - target[:, :-1])
    dy = (rgb[1:] - rgb[:-1]) - (target[1:] - target[:-1])
    wx = torch.minimum(weight[:, 1:], weight[:, :-1])
    wy = torch.minimum(weight[1:], weight[:-1])
    return ((dx.abs().mean(-1) * wx).sum() + (dy.abs().mean(-1) * wy).sum()) / (wx.sum() + wy.sum()).clamp_min(1)


def crop_render(world, record):
    view, k = record['view'], record['k']
    w, h = record['size']
    rgb, alpha, _ = rasterization(*world, view[None], k[None], w, h, near_plane=.2, far_plane=300, packed=False)
    return (rgb[0] + (1 - alpha[0]) * record['sky']).clamp(0, 1)


def vehicle_world(gs, frame, track, ids, local):
    """Replace just the fitted rigid body's world tensors in the unchanged scene."""
    with torch.no_grad():
        original = gs.world(frame)
        pose = original[0].new_tensor(gs.scene.track_pose(track, frame))
        if gs.pose_delta is not None:
            pose = pose + gs.pose_delta[track, frame]
    if '_pose' in local:
        pose = pose + local['_pose']
    c, s = pose[2].cos(), pose[2].sin()
    x, y, z = local['means'].unbind(-1)
    means = torch.stack((c * x - s * y + pose[0], s * x + c * y + pose[1], z), dim=-1)
    zero = pose.new_zeros(())
    rotation = torch.stack(((pose[2] / 2).cos(), zero, zero, (pose[2] / 2).sin()))
    quats = quat_mul(rotation, F.normalize(local['quats'], dim=-1))
    vehicle = (means, quats, local['scales'].exp(), local['opacities'].sigmoid(), local['colors'].sigmoid())
    return tuple(all_values.index_copy(0, ids, values) for all_values, values in zip(original, vehicle))


@torch.no_grad()
def scores(rgb, record):
    target, core = record['target'], record['core']
    report = {'psnr': float(-10 * (rgb - target).square().mean().clamp_min(1e-10).log10()),
              'edge_mae': float(edge_error(rgb, target, record['weight']))}
    if core.any():
        report['vehicle_core_psnr'] = float(-10 * (rgb[core] - target[core]).square().mean().clamp_min(1e-10).log10())
    return report


def refine(clip, source, output, track_id, steps, seed, appearance_only=False, color_only=False,
           conservative=False, tune_vehicle_pose=False, class_aware=None, protect_actor_mask=False):
    original, destination = clip / source, clip / output
    if destination.exists():
        raise FileExistsError(destination)
    gs, scene = load_teacher(clip, name=source, class_aware=class_aware)
    matching = [i for i, item in enumerate(scene.tracks) if item['id'] == track_id
                and item['cls'] in ('vehicle', 'motorcycle', 'pedestrian')]
    if len(matching) != 1:
        raise ValueError(f'Track {track_id} is absent or ambiguous under the source track policy')
    track = matching[0]
    ids = (gs.params['owner'] == track).nonzero().flatten()
    if not len(ids):
        raise ValueError('Vehicle has no Gaussians')
    records = views_for_vehicle(gs, scene, track, ids, protect_actor_mask)
    train = [key for key in scene.train_views if key in records]
    test = [key for key in scene.test_views if key in records]
    if len(train) < 6 or not test:
        raise ValueError(f'Insufficient vehicle views: {len(train)} train and {len(test)} held out')
    print(f'Track {track_id}: {len(ids)} Gaussians, {len(train)} train views, {len(test)} held out', flush=True)

    initial = {key: gs.params[key][ids].detach() for key in ('means', 'quats', 'scales', 'opacities', 'colors')}
    limits = dict(means=.10, quats=.30, scales=.75, opacities=2.0, colors=3.5)
    if conservative:
        limits = dict(means=.02, quats=.08, scales=.15, opacities=.4, colors=.7)
    fields = ('colors', 'opacities') if appearance_only else tuple(initial)
    if color_only:
        fields = ('colors',)
        limits['colors'] = .7
    delta = {key: torch.nn.Parameter(torch.zeros_like(initial[key])) for key in fields}
    optimizer = torch.optim.Adam(delta.values(), lr=.022)
    if tune_vehicle_pose:
        pose_frames = sorted({frame for frame, _ in train})
        pose_times = torch.tensor(pose_frames, device=gs.dev)
        pose_delta = torch.nn.Parameter(torch.zeros(len(pose_frames), 3, device=gs.dev))
        pose_limit = torch.tensor([.12, .12, .045], device=gs.dev)
        optimizer.add_param_group({'params': [pose_delta], 'lr': .015})

        def offset(frame):
            right = int(torch.searchsorted(pose_times, frame).clamp(0, len(pose_frames) - 1))
            left = max(0, right - 1)
            fraction = min(1., max(0., (frame - pose_frames[left]) / max(1, pose_frames[right] - pose_frames[left])))
            return ((1 - fraction) * pose_delta[left].tanh() + fraction * pose_delta[right].tanh()) * pose_limit
    rng = np.random.default_rng(seed)
    for step in range(steps):
        key = train[rng.integers(len(train))]
        record = records[key]
        local = initial | {name: initial[name] + limits[name] * value.tanh() for name, value in delta.items()}
        if tune_vehicle_pose:
            local['_pose'] = offset(key[0])
        rgb = crop_render(vehicle_world(gs, key[0], track, ids, local), record)
        weight = record['weight']
        photo = ((rgb - record['target']).abs().mean(-1) * weight).sum() / weight.sum().clamp_min(1)
        edges = edge_error(rgb, record['target'], weight)
        prior = sum(tensor.tanh().square().mean() for tensor in delta.values())
        loss = photo + .65 * edges + .004 * prior
        if tune_vehicle_pose:
            shifts = pose_delta.tanh()
            loss = loss + .002 * shifts.square().mean() + .01 * (shifts[1:] - shifts[:-1]).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 150 == 0 or step + 1 == steps:
            print(f'{step + 1}/{steps}: RGB={photo.item():.5f} edges={edges.item():.5f}', flush=True)

    state = torch.load(original / 'gaussians.pt', map_location='cpu', weights_only=True)
    updated = {}
    for name in fields:
        tensor = initial[name]
        new = (tensor + limits[name] * delta[name].detach().tanh()).to(state[name].dtype)
        if not torch.isfinite(new).all():
            raise ValueError(f'Non-finite vehicle {name}')
        state[name][ids.cpu()] = new.cpu()
        updated[name] = new.float()
    updated = initial | updated
    if tune_vehicle_pose:
        if 'pose_delta' not in state:
            state['pose_delta'] = torch.zeros(len(scene.tracks), scene.n, 3)
        for frame in scene.tracks[track]['frames']:
            state['pose_delta'][track, frame] += offset(frame).detach().cpu()

    rows = []
    with torch.no_grad():
        for frame, camera in test:
            record = records[frame, camera]
            if tune_vehicle_pose:
                updated['_pose'] = offset(frame)
            a = crop_render(gs.world(frame), record)
            b = crop_render(vehicle_world(gs, frame, track, ids, updated), record)
            outside = record['outside']
            spill = float((a[outside] - b[outside]).abs().mean()) if outside.any() else None
            rows.append(dict(frame=frame, camera=camera, before=scores(a, record), after=scores(b, record),
                             masked_core_pixels=record['masked_core_pixels'],
                             outside_rgb_mae=spill))
    report = dict(source=source, track_id=track_id, track_index=track, steps=steps, seed=seed,
                  actor_class=scene.tracks[track]['cls'], class_aware=scene.class_aware,
                  appearance_only=appearance_only, color_only=color_only, conservative=conservative,
                  tune_vehicle_pose=tune_vehicle_pose, train_views=train, heldout=rows)
    report['protect_actor_mask'] = protect_actor_mask
    destination.mkdir()
    torch.save(state, destination / 'gaussians.pt')
    shutil.copyfile(original / 'sky.pt', destination / 'sky.pt')
    metadata = dict(class_aware=scene.class_aware, track_ids=[t['id'] for t in scene.tracks],
                    n_moving_tracks=len(scene.tracks), n_gaussians=len(state['owner']), source=source)
    (destination / 'metrics.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    (destination / 'vehicle_refinement.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(rows, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('clip', type=Path)
    parser.add_argument('--source', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--track-id', required=True, type=int)
    parser.add_argument('--steps', default=900, type=int)
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--appearance-only', action='store_true', help='Freeze the vehicle geometry during refinement')
    parser.add_argument('--color-only', action='store_true', help='Refine bounded vehicle color with fixed opacity')
    parser.add_argument('--conservative', action='store_true', help='Bound vehicle motion to 2 cm and scale changes to 16 percent')
    parser.add_argument('--tune-vehicle-pose', action='store_true', help='Fit smooth vehicle pose offsets on training views')
    parser.add_argument('--class-aware', action=argparse.BooleanOptionalAction, default=None,
                        help='Source policy for legacy teachers without stored class metadata')
    parser.add_argument('--protect-actor-mask', action='store_true',
                        help='Exempt the tracked actor footprint from coarse transient mask dilation')
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('--steps must be positive')
    if args.color_only and args.appearance_only:
        parser.error('Select either --color-only or --appearance-only')
    refine(args.clip, args.source, args.output, args.track_id, args.steps, args.seed, args.appearance_only,
           args.color_only, args.conservative, args.tune_vehicle_pose, args.class_aware, args.protect_actor_mask)


if __name__ == '__main__':
    main()
