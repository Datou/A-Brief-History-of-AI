"""Exact source-node sampling with cached membership and tensor interleaving.

Same CPU generator calls, ordering and selected indices as anna.sample_nodes.
No target tensors, changed batch size or changed regularization math.
"""
import torch


def prepare_members(episode):
    group = episode['group']
    node_kind = episode['kind'][group]
    return [[(group == g).nonzero()[:, 0] for g in torch.unique(group[node_kind == cls])]
            for cls in (1, 2, 3, 4)]


def sample_members(members, seed, per_class=128):
    if per_class < 1:
        raise ValueError('Source sampling budget must be positive')
    generator = torch.Generator().manual_seed(seed)
    chosen = []
    for groups in members:
        if not groups:
            continue
        # Draw EVERY original permutation in the original order; later classes
        # must see exactly the same generator state, even if the budget fills early.
        queues = [nodes[torch.randperm(len(nodes), generator=generator)[:per_class]] for nodes in groups]
        if len(queues) == 1:
            interleaved = queues[0]
        elif all(q.numel() == queues[0].numel() for q in queues):
            interleaved = torch.stack(queues, dim=1).reshape(-1)
        else:
            padded = torch.full((max(q.numel() for q in queues), len(queues)), -1, dtype=torch.long)
            for j, queue in enumerate(queues):
                padded[:queue.numel(), j] = queue
            interleaved = padded.reshape(-1)
            interleaved = interleaved[interleaved >= 0]
        chosen.append(interleaved[:per_class])
    if not chosen:
        raise ValueError('No supported source points for ANNA')
    return torch.cat(chosen)
