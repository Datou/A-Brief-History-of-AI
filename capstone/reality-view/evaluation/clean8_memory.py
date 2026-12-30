"""Optional multi-observation LiDAR evidence for the eight-frame residual head.

Inputs to the renderer are a sensor prefix, the same frozen Gaussian scene
and the query rig. No truth, future scans, labels or Painter are needed.
"""
import argparse
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

from build_clean8_cache import LOGS, H, W, CausalClip, prepare, device, orbit_camera, load_reconstructor
from causal_video import future_transforms
from model import render
from static_surfels import static_surfels, replace_context


def fuse_layers(layers, voxel=.24):
    """One vote per scan per voxel. Retain latest footprint, fuse consistent colors."""
    merged = {k: torch.cat([layer[k] for layer in layers]) for k in layers[0]}
    if not len(merged['means']):
        return merged
    xyz = merged['means']
    scan = torch.cat([torch.full_like(v['group'], i) for i, v in enumerate(layers)])
    # Signed world cells packed into 3x20 bits. Scan identity is kept separate.
    q = (xyz / voxel).floor().long()
    if q.abs().max() >= 2**19:
        raise ValueError('Voxel coordinate overflow')
    x, y, z = (q + 2**19).unbind(1)
    _, cell = torch.unique((x << 40) + (y << 20) + z, return_inverse=True)
    ids = cell * len(layers) + scan
    keys, inverse = torch.unique(ids, return_inverse=True)
    pick = keys.new_full(keys.shape, -1)
    pick.scatter_reduce_(0, inverse, torch.arange(len(ids), device=xyz.device), reduce='amax')
    # keys are ordered by cell then by scan time.
    group = cell[pick]
    last = torch.cat([group[1:] != group[:-1], group.new_ones(1, dtype=torch.bool)])
    newest = pick[last]
    rgb = merged['colors'][pick]
    quat = merged['quats'][pick]
    w, a, b, c = quat.unbind(1)
    normal = F.normalize(torch.stack([2*(a*c+w*b), 2*(b*c-w*a), 1-2*(a*a+b*b)], 1), dim=1)
    alignment = (normal * normal[last][group]).sum(1).abs().clamp_max(1.)
    color_gap = (rgb - rgb[last][group]).abs().mean(1)
    age = len(layers) - 1 - scan[pick]
    votes = alignment.pow(4) * torch.exp(-5 * color_gap - .10 * age)
    mass = xyz.new_zeros(len(newest)).index_add_(0, group, votes)
    colors = xyz.new_zeros(len(newest), 3).index_add_(0, group, votes[:, None] * rgb)
    result = {k: v[newest] for k, v in merged.items()}
    result['colors'] = colors / mass.clamp_min(1e-6)[:, None]
    result['opacities'] = .985 * (1 - torch.exp(-mass))
    return result


def history_frames(anchor):
    return sorted({anchor - lag for lag in (0, 1, 2, 4, 8, 12, 16, 24, 32, 48, 64) if anchor - lag >= 1})


def limit_footprints(scene, n, view, K, max_sigma_px=3.):
    """Limit virtual-view size of the inserted surfels, leaving learned layers intact.

    The Frobenius norm bounds the pinhole projection Jacobian. Reduce the
    three axes together, preserving the orientation and anisotropy.
    """
    p = scene['means'][:n] @ view[:3, :3].T + view[:3, 3]
    z = p[:, 2].clamp_min(.2)
    slope = (p[:, :2] / z[:, None]).square().sum(1)
    norm = torch.maximum(K[0, 0], K[1, 1]) * (2 + slope).sqrt() / z
    scales = scene['scales'][:n]
    shrink = (max_sigma_px / (norm * scales.amax(1)).clamp_min(1e-6)).clamp_max(1.)
    return dict(scene, scales=torch.cat([scales * shrink[:, None], scene['scales'][n:]]))


@torch.no_grad()
def render_views(model, stream, anchor, yaws, cache=None, limit=False):
    cache = {} if cache is None else cache
    data = device(prepare(stream, anchor, anchor % 6)[0])
    base, _ = model(data)
    frames = history_frames(anchor)
    for f in frames:
        if f not in cache:
            d = data if f == anchor else device(prepare(stream, f, f % 6)[0])
            cache[f] = static_surfels(stream, d, f)[0]
    memory = fuse_layers([cache[f] for f in frames])
    scene = replace_context(base, data, memory)
    for yaw in yaws:
        P, K, _ = orbit_camera(yaw)
        P, K = torch.as_tensor(P, device='cuda'), torch.as_tensor(K, device='cuda')
        K[0] *= W / 640
        K[1] *= H / 360
        features = []
        for offset in range(1, 9):
            ego, transforms = future_transforms(data, offset * data['dt'])
            future = dict(data, K=K, width=W, height=H, transform=transforms)
            view = (ego @ P).inverse()
            g = limit_footprints(scene, len(memory['means']), view, K) if limit else scene
            rgb, depth, alpha, owner = render(g, future, dict(view=view))
            features.append(torch.cat([rgb, (depth / 60).clamp(0, 1)[..., None], alpha[..., None],
                                       owner[..., :1], owner[..., 1:].sum(-1, keepdim=True)], -1))
        yield yaw, torch.stack(features).permute(0, 3, 1, 2)[None].contiguous()


def filename(meta):
    return f"{meta['clip']}-f{meta['anchor']}-yaw{meta.get('yaw', 0):+.0f}.pt"


def main():
    from train_clean8_gate import audited_records
    ap = argparse.ArgumentParser()
    ap.add_argument('--proxy', type=Path, required=True)
    ap.add_argument('--work', type=Path, required=True)
    ap.add_argument('--limit', action='store_true', help='Evaluate projection limit with frozen memory heads')
    args = ap.parse_args()
    torch.set_num_threads(4)
    folder = args.work / ('memory-limited' if args.limit else 'memory')
    folder.mkdir(exist_ok=True)
    model, step = load_reconstructor()
    if step != 27187:
        raise ValueError('Unexpected Gaussian model')
    splits = ['validation', 'extra', 'orbit', 'unseen-yaw']
    if not args.limit:
        splits = ['train', 'orbit-train'] + splits
    for split in splits:
        pending = defaultdict(list)
        for rec in audited_records(args.proxy, args.work, split):
            m = rec['meta']
            if not (folder / filename(m)).exists():
                pending[m['clip'], m['anchor']].append(m.get('yaw', 0))
        previous = None
        for (clip, anchor), yaws in sorted(pending.items()):
            if previous != clip:
                cache = {}
                stream = CausalClip(LOGS / clip)
                previous = clip
            for yaw, features in render_views(model, stream, anchor, yaws, cache, limit=args.limit):
                if not torch.isfinite(features).all():
                    raise ValueError('Non-finite memory')
                path = folder / filename(dict(clip=clip, anchor=anchor, yaw=yaw))
                tmp = path.with_suffix('.tmp')
                torch.save(features.cpu(), tmp)
                tmp.replace(path)
                print(split, path.name, flush=True)


if __name__ == '__main__':
    main()
