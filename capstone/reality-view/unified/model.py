"""One conditional point encoder, ground/actor heads, one GS renderer.

No per-clip trainable weights or instance-ID lookup. Geometry remains sensor anchored;
object-conditioned learned query points supply a small, explicitly unobserved prior.
"""
import torch
from torch import nn
from torch.nn import functional as F
from gsplat import rasterization

VERSION = 'unified-road-actors-v5'


class Reconstructor(nn.Module):
    def __init__(self, width=64, queries=128):
        super().__init__()
        self.config = {'width': width, 'queries': queries}
        self.encoder = nn.Sequential(nn.Linear(12, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU())
        def head():
            return nn.Sequential(nn.Linear(width * 3, width), nn.SiLU(), nn.Linear(width, 14))
        self.ground = head()
        self.vehicle = head()  # Historical checkpoint key; now the class-conditioned actor head.
        # Canonical locations/features are shared across ALL vehicles, conditioned by observations.
        rng = torch.Generator().manual_seed(47)
        self.query_xyz = nn.Parameter(torch.rand(queries, 3, generator=rng) * .8 - .4)
        self.query_xyz.data[:, 2] += .5
        self.query_feature = nn.Parameter(torch.randn(queries, width, generator=rng) * .01)
        for module in (self.ground, self.vehicle):
            nn.init.zeros_(module[-1].weight)
            nn.init.zeros_(module[-1].bias)

    def forward(self, episode, baseline=False):
        xyz, rgb, group = episode['xyz'], episode['rgb'], episode['group']
        kind, dims = episode['kind'], episode['dims']
        node_kind = kind[group]
        spacing = episode['spacing']
        base = {'means': xyz, 'scales': episode.get('surface_scales', spacing[:, None].expand(-1, 3)),
                'quats': episode.get('surface_quats', xyz.new_tensor([1., 0., 0., 0.]).expand(len(xyz), 4)),
                'opacities': torch.full_like(spacing, .8), 'colors': rgb,
                'group': group, 'prior': torch.zeros_like(group, dtype=torch.bool)}
        base['scales'] = base['scales'].clone()
        ground = node_kind == 1
        base['scales'][ground, 2] = .005
        if 'scale_cap' in episode:
            base['scales'] = torch.minimum(base['scales'],episode['scale_cap'][:,None])
        if baseline:
            return base
        scale = dims[group].clamp_min(.2)
        features = torch.cat([xyz / scale, rgb, episode['seen'][:, None],
                              spacing[:, None] / .2, F.one_hot(node_kind, 5)[:, 1:].float()], -1)
        encoded = self.encoder(features)
        groups = len(kind)
        total = encoded.new_zeros(groups, encoded.shape[-1]).index_add(0, group, encoded)
        count = torch.bincount(group, minlength=groups).clamp_min(1)[:, None]
        average = total / count
        maximum = encoded.new_full((groups, encoded.shape[-1]), -torch.inf)
        maximum.scatter_reduce_(0, group[:, None].expand_as(encoded), encoded, reduce='amax')
        maximum = maximum.nan_to_num(neginf=0.)
        local = encoded[episode['neighbors']].mean(1)
        joined = torch.cat([encoded, local, maximum[group]], -1)
        delta = torch.zeros(len(xyz), 14, device=xyz.device)
        actor = node_kind >= 2
        if ground.any():
            delta[ground] = self.ground(joined[ground])
        if actor.any():
            delta[actor] = self.vehicle(joined[actor])
        active = ground | actor
        offsets = torch.tanh(delta[:, :3]) * xyz.new_tensor([.12, .12, .12])
        offsets[ground, 2] *= 1 / 6   # Ground can move at most 2 cm vertically.
        base['means'] = xyz + offsets
        base['scales'] = base['scales'] * torch.exp(delta[:, 3:6].tanh())
        if 'scale_cap' in episode:
            base['scales'] = torch.minimum(base['scales'],1.5*episode['scale_cap'][:,None])
        # Surface thickness stays 5 mm; footprint and color can resolve road markings.
        base['scales'] = torch.stack([base['scales'][:, 0], base['scales'][:, 1],
                                      torch.where(ground, spacing.new_tensor(.005), base['scales'][:, 2])], -1)
        base['quats'] = F.normalize(base['quats'] + delta[:, 6:10].tanh() * .2, dim=-1)
        base['quats'] = torch.where(ground[:, None], xyz.new_tensor([1., 0., 0., 0.]), base['quats'])
        base['opacities'] = torch.sigmoid(torch.logit(base['opacities']) + delta[:, 10])
        base['colors'] = torch.where(active[:, None], (rgb + .25 * delta[:, 11:14].tanh()).clamp(0, 1), rgb)
        # Fixed context stays measured. Only four-wheel vehicles get canonical completion
        # queries; sharing a residual decoder must not impose a car template on a person.
        vehicles = (kind == 2).nonzero()[:, 0]
        if len(vehicles) and self.config['queries']:
            nq = self.config['queries']
            qg = vehicles.repeat_interleave(nq)
            qf = self.query_feature.repeat(len(vehicles), 1)
            qd = self.vehicle(torch.cat([qf, average[qg], maximum[qg]], -1))
            canonical = self.query_xyz.clamp(-.6, 1.1).repeat(len(vehicles), 1)
            qm = canonical * dims[qg] + qd[:, :3].tanh() * .2
            extra = {'means': qm, 'scales': .08 * torch.exp(qd[:, 3:6].tanh()),
                     'quats': F.normalize(xyz.new_tensor([1., 0., 0., 0.]) + qd[:, 6:10].tanh() * .2, dim=-1),
                     'opacities': torch.sigmoid(qd[:, 10] - 4.), 'colors': torch.sigmoid(qd[:, 11:14]),
                     'group': qg, 'prior': torch.ones_like(qg, dtype=torch.bool)}
            base = {k: torch.cat([v, extra[k]]) for k, v in base.items()}
        return base


def world(gaussians, transforms):
    group = gaussians['group']
    T = transforms[group]
    means = (T[:, :3, :3] @ gaussians['means'][:, :, None]).squeeze(-1) + T[:, :3, 3]
    yaw = torch.atan2(T[:, 1, 0], T[:, 0, 0])
    c, s = torch.cos(yaw / 2), torch.sin(yaw / 2)
    w, x, y, z = gaussians['quats'].unbind(-1)
    quats = torch.stack([c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w], -1)
    return means, quats


def render(gaussians, episode, target):
    means, quats = world(gaussians, episode['transform'])
    # Ownership features use the SAME alpha/depth ordering as RGB, including context occlusion.
    kind = episode['kind'][gaussians['group']]
    features = torch.cat([gaussians['colors'], *[(kind == i)[:, None] for i in (1, 2, 3, 4)]], -1).float()
    output, alpha, _ = rasterization(means, quats, gaussians['scales'], gaussians['opacities'], features,
                                     target['view'][None], episode['K'][None], episode['width'], episode['height'],
                                     render_mode='RGB+ED', packed=False, near_plane=.2, far_plane=200. if 'background' in gaussians else 100.)
    rgb = output[0, ..., :3]
    # Sky has no LiDAR surface. Composite it behind GS on upward rays, using source-only RGB.
    height, width = episode['height'], episode['width']
    y, x = torch.meshgrid(torch.arange(height, device=means.device) + .5,
                         torch.arange(width, device=means.device) + .5, indexing='ij')
    K = episode['K']
    rays = torch.stack([(x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], torch.ones_like(x)], -1)
    c2w = torch.linalg.inv(target['view'])
    up = (rays @ c2w[:3, :3].T)[..., 2] > 0
    if 'background' in gaussians:
        from rgb_causal_model import background_color
        background=background_color(gaussians['background'],rays@c2w[:3,:3].T)
        rgb=rgb+(1-alpha[0])*background
    else:
        rgb = rgb + (1 - alpha[0]) * up[..., None] * episode['sky_rgb']
    return rgb, output[0, ..., -1], alpha[0, ..., 0], output[0, ..., 3:7]


def reconstruction_loss(prediction, target, reference_ownership=None):
    rgb, depth, alpha, ownership = prediction
    gt = target['rgb'].float() / 255.
    kind = target['kind']
    losses = []
    metrics = {}
    # Separate means prevent abundant road pixels from swallowing small vehicles.
    for cls, name, weight in ((1, 'ground', 1.), (2, 'vehicle', 2.),
                              (3, 'motorcycle', 2.), (4, 'pedestrian', 2.)):
        mask = kind == cls
        if not mask.any():
            continue
        error = (rgb - gt).abs().mean(-1)
        squared = (rgb - gt).square().mean(-1)
        losses.append(weight * (.5 * error[mask].mean() + squared[mask].mean()))
        # Protect source-supported coverage instead of forcing uncertain/moving limbs
        # to become opaque blobs. This constraint is identical for every actor class.
        own = ownership[..., cls - 1]
        losses.append(.15 * weight * (1 - own[mask]).mean())
        if reference_ownership is not None:
            reference = reference_ownership[..., cls - 1].detach()
            losses.append(weight * (reference[mask] - own[mask]).clamp_min(0).mean())
        mse = squared[mask].mean()
        metrics[name + '_mse'] = float(mse.detach())
        metrics[name + '_coverage'] = float(own[mask].detach().mean())
        if cls == 1:
            # Bright achromatic ground is a marking proxy, not a simulator semantic mask.
            marking = mask & (gt.min(-1).values > .72) & ((gt.max(-1).values - gt.min(-1).values) < .08)
            if marking.sum() >= 8:
                losses.append(error[marking].mean())
                metrics['marking_l1'] = float(error[marking].detach().mean())
                metrics['marking_pixels'] = int(marking.sum())
        # Strong image gradients include lane lines, wheels and thin structures. No outlier trimming.
        edge_x = (gt[:, 1:] - gt[:, :-1]).abs().mean(-1) > .1
        edge_mask = mask[:, 1:] & mask[:, :-1] & edge_x
        if edge_mask.any():
            grad = ((rgb[:, 1:] - rgb[:, :-1]) - (gt[:, 1:] - gt[:, :-1])).abs().mean(-1)
            losses.append(.5 * weight * grad[edge_mask].mean())
            metrics[name + '_edge_l1'] = float(grad[edge_mask].detach().mean())
    valid = target['depth'].isfinite() & (kind >= 1) & (kind <= 4)
    if valid.any():
        measured = target['depth'][valid]
        # RGB+ED is already alpha-normalized. Empty rays get a coverage penalty separately.
        relative = ((depth[valid] - measured) / measured.clamp_min(1)).abs()
        losses.append(.1 * (alpha[valid].detach() * relative).mean())
        # Penalize opacity in front of the first return, not unseen space behind it.
        free = ((measured - depth[valid] - .15).clamp_min(0) / measured.clamp_min(1))
        losses.append(.2 * (free * alpha[valid]).mean())
    if not losses:
        raise ValueError('No supported road/vehicle pixels in target view')
    return sum(losses), metrics


def to_device(episode, device):
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in episode.items() if k != 'targets'}


def target_to_device(target, device):
    return {k: v.to(device) for k, v in target.items()}
