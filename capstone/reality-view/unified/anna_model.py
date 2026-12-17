"""New shared Gaussian decoder for ANNA-from-scratch experiments.

No old learned tensors, per-scene parameters or asset-ID embeddings. Source
anchors preserve measured evidence; three learned feature levels condition both
adaptive surface Gaussians and completion queries for every traffic-actor class.
Unknown completion remains explicitly marked as prior, never measured LiDAR.
"""
import torch
from torch import nn
from torch.nn import functional as F

VERSION = 'anna-shared-gaussians-v1'


class Reconstructor(nn.Module):
    def __init__(self, width=128, queries=256):
        super().__init__()
        self.config = dict(width=width, queries=queries)
        self.encoder = nn.Sequential(nn.Linear(17, width), nn.SiLU(),
                                     nn.Linear(width, width), nn.SiLU(),
                                     nn.Linear(width, width), nn.SiLU())
        self.surface = nn.Sequential(nn.Linear(width * 4, width * 2), nn.SiLU(),
                                     nn.Linear(width * 2, width), nn.SiLU(), nn.Linear(width, 14))
        self.query_features = nn.Parameter(torch.randn(queries, width) * .02)
        # Learn a shared normalized volume, not a fixed car-shaped template. Class,
        # source dimensions and pooled evidence condition every query separately.
        self.query_logits = nn.Parameter(torch.logit(torch.rand(queries, 3) * .9 + .05))
        self.completion = nn.Sequential(nn.Linear(width * 3 + 8, width * 2), nn.SiLU(),
                                        nn.Linear(width * 2, width), nn.SiLU(), nn.Linear(width, 14))
        for head in (self.surface, self.completion):
            nn.init.zeros_(head[-1].weight); nn.init.zeros_(head[-1].bias)

    def forward(self, episode, baseline=False):
        xyz, rgb, group = episode['xyz'], episode['rgb'], episode['group']
        kind, dims, spacing = episode['kind'], episode['dims'], episode['spacing']
        node_kind = kind[group]
        scales = episode.get('surface_scales', spacing[:, None].expand(-1, 3)).clone()
        quats = episode.get('surface_quats', xyz.new_tensor([1., 0., 0., 0.]).expand(len(xyz), 4))
        ground = node_kind == 1
        scales[ground, 2] = .01  # Initialization only; learned thickness is not fixed.
        if 'scale_cap' in episode:
            scales = torch.minimum(scales, episode['scale_cap'][:, None])
        base = dict(means=xyz, scales=scales.clamp_min(.002), quats=quats,
                    colors=rgb, opacities=torch.full_like(spacing, .8), group=group,
                    prior=torch.zeros_like(group, dtype=torch.bool))
        if baseline:
            return base
        # Surface normals from the initial covariance; RGB/LiDAR validity and class
        # are observable inputs, while instance names and target pixels are absent.
        w, x, y, z = quats.unbind(-1)
        normal = torch.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x*x + y*y)], -1)
        planar = episode.get('surface_planar', torch.zeros_like(group, dtype=torch.bool))
        features = torch.cat([xyz / dims[group].clamp_min(.2), rgb,
                              episode['seen'][:, None], spacing.clamp_min(.002).log()[:, None],
                              F.one_hot(node_kind, 5).float(), normal, planar[:, None].float()], -1)
        encoded = self.encoder(features)
        count = torch.bincount(group, minlength=len(kind)).clamp_min(1)[:, None]
        average = encoded.new_zeros(len(kind), encoded.shape[-1]).index_add(0, group, encoded) / count
        maximum = encoded.new_full((len(kind), encoded.shape[-1]), -torch.inf)
        maximum.scatter_reduce_(0, group[:, None].expand_as(encoded), encoded, reduce='amax')
        maximum = maximum.nan_to_num(neginf=0.)
        local = encoded[episode['neighbors']].mean(1)
        active = node_kind >= 1
        delta = xyz.new_zeros(len(xyz), 14)
        joined = torch.cat([encoded[active], local[active], average[group[active]], maximum[group[active]]], -1)
        delta[active] = self.surface(joined)
        # Bounds follow observed density/body dimensions, replacing the old
        # fixed 12cm correction. Sensor depth/empty-ray losses remain essential.
        actor_radius = (dims[group].amax(-1) * .15 + spacing * .5).clamp(.03, .8)
        radius = torch.where(ground, (spacing * .8 + .02).clamp(.03, .15), actor_radius)
        offset = delta[:, :3].tanh() * radius[:, None]
        offset = torch.stack([offset[:, 0], offset[:, 1],
                              torch.where(ground, delta[:, 2].tanh() * .08, offset[:, 2])], -1)
        learned_scales = (scales * delta[:, 3:6].clamp(-3, 2.5).exp()).clamp_min(.002)
        if 'scale_cap' in episode:
            learned_scales = torch.minimum(learned_scales, 4 * episode['scale_cap'][:, None])
        base.update(means=xyz + offset,
                    scales=torch.where(active[:, None], learned_scales, base['scales']),
                    quats=F.normalize(quats + .6 * delta[:, 6:10].tanh(), dim=-1),
                    colors=torch.where(active[:, None], (rgb + .5 * delta[:, 11:14].tanh()).clamp(0, 1), rgb),
                    opacities=torch.sigmoid(torch.logit(base['opacities']) + delta[:, 10]))
        actors = (kind >= 2).nonzero()[:, 0]
        nq = self.config['queries']
        if nq and len(actors):
            qg = actors.repeat_interleave(nq)
            qf = self.query_features.repeat(len(actors), 1)
            conditioned = torch.cat([qf, average[qg], maximum[qg], F.one_hot(kind[qg], 5).float(),
                                     dims[qg].clamp_min(.2).log()], -1)
            qd = self.completion(conditioned)
            canonical = torch.sigmoid(self.query_logits.repeat(len(actors), 1) + qd[:, :3])
            means = (canonical - xyz.new_tensor([.5, .5, 0.])) * dims[qg]
            size = (dims[qg].amin(-1) / max(2., nq ** (1 / 3))).clamp(.015, .12)[:, None]
            extra = dict(means=means, scales=(size * qd[:, 3:6].clamp(-3, 2).exp()).clamp_min(.003),
                         quats=F.normalize(xyz.new_tensor([1., 0., 0., 0.]) + qd[:, 6:10].tanh(), dim=-1),
                         opacities=torch.sigmoid(qd[:, 10] - 5.), colors=torch.sigmoid(qd[:, 11:14]),
                         group=qg, prior=torch.ones_like(qg, dtype=torch.bool))
            base = {k: torch.cat([v, extra[k]]) for k, v in base.items()}
        return base


class Activations:
    def __init__(self, model):
        self.values = []
        self.handles = [model.encoder[i].register_forward_hook(self.capture) for i in (1, 3, 5)]

    def capture(self, module, inputs, output):
        self.values.append(output)

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear(); self.values.clear()
