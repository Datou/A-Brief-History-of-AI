"""ANNA adaptation for source-only point features from multiple clips.

Based on Matteo Peluso's MIT-licensed ANNA, commit
7d2f109b22e354c0d9d2502bd41289be8039bb20. Original and license:
third_party/anna/. No semantic labels, instance IDs or target images choose kNN.
"""
import torch
from torch.nn import functional as F


def alignment_loss(layers, generator, anchors=512, pool=1024, ks=(128, 5)):
    if len(layers) != len(ks) or not layers:
        raise ValueError('One k value required for each activation layer')
    n = len(layers[0])
    if n < 2 or any(len(h) != n or h.ndim != 2 for h in layers):
        raise ValueError('ANNA needs matching layers with at least two samples')
    pool = min(pool, n)
    anchors = min(anchors, pool)
    idx = torch.randperm(n, device=layers[0].device, generator=generator)[:pool]
    anc = idx[:anchors]
    ar = torch.arange(anchors, device=idx.device)
    terms = []
    for h, k in zip(layers, ks):
        if k < 1:
            raise ValueError('Neighbour count must be positive')
        z = F.normalize((h - h.mean(0)) / h.std(0, unbiased=False).clamp_min(1e-6), dim=-1, eps=1e-8)
        with torch.no_grad():
            similarity = z[anc] @ z[idx].T
            similarity[ar, ar] = -2.
            neighbors = idx[similarity.topk(min(k, pool - 1), dim=1).indices]
        terms.append((z[anc, None] - z[neighbors]).square().sum(-1).mean())
    return torch.stack(terms).mean()


def sample_nodes(episode, seed, per_class=128):
    """Balance supported classes and instances; selection is fixed across arms.

Only sampling for the regularizer; no source Gaussian or support is removed.
"""
    generator = torch.Generator().manual_seed(seed)
    node_kind = episode['kind'][episode['group']]
    chosen = []
    for cls in (1, 2, 3, 4):
        groups = torch.unique(episode['group'][node_kind == cls])
        if not len(groups):
            continue
        queues = []
        for group in groups:
            nodes = (episode['group'] == group).nonzero()[:, 0]
            queues.append(nodes[torch.randperm(len(nodes), generator=generator)[:per_class]])
        # Interleave instances so a long bus cannot fill the whole class budget.
        candidates = [q[i:i+1] for i in range(per_class) for q in queues if i < len(q)]
        chosen.append(torch.cat(candidates)[:per_class])
    if not chosen:
        raise ValueError('No supported source points for ANNA')
    return torch.cat(chosen)


class EncoderActivations:
    """Explicit temporary hooks; model/checkpoint/inference API stays unchanged."""
    def __init__(self, model):
        self.values = []
        self.handles = [model.encoder[i].register_forward_hook(self.capture) for i in (1, 3)]

    def capture(self, module, inputs, output):
        self.values.append(output)

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.values.clear()
