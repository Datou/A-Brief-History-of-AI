"""Small, inspectable LoRA adapters; pretrained Linear modules remain frozen."""
from contextlib import contextmanager
import math
import re
import torch
from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Module):
    def __init__(self, base, rank=8, alpha=8):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.a = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device, dtype=torch.float32))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.multiplier = alpha / rank
        self.enabled = True

    def forward(self, x):
        y = self.base(x)
        if not self.enabled:
            return y
        update = F.linear(F.linear(x.to(self.a.dtype), self.a), self.b)
        return y + update.to(y.dtype) * self.multiplier


def inject(model, rank=8):
    model.requires_grad_(False)
    names = [n for n, m in model.named_modules() if isinstance(m, nn.Linear)
             and re.fullmatch(r'encoder\.aggregator\.(frame_blocks|global_blocks)\.\d+\.attn\.(qkv|proj)', n)]
    if len(names) != 96:
        raise ValueError(f'Expected 96 official attention projections, got {len(names)}')
    for name in names:
        parent, attr = name.rsplit('.', 1)
        module = model.get_submodule(parent)
        setattr(module, attr, LoRALinear(getattr(module, attr), rank, rank))
    return names


@contextmanager
def disabled(model):
    modules = [m for m in model.modules() if isinstance(m, LoRALinear)]
    previous = [m.enabled for m in modules]
    try:
        for m in modules:
            m.enabled = False
        yield
    finally:
        for m, value in zip(modules, previous):
            m.enabled = value


def trainable(model):
    return {n: p for n, p in model.named_parameters() if p.requires_grad}


def adapter_state(model):
    return {n: p.detach().cpu().clone() for n, p in trainable(model).items()}


def load_adapter(model, state):
    params = trainable(model)
    if params.keys() != state.keys():
        raise ValueError('Adapter layout changed')
    with torch.no_grad():
        for name, p in params.items():
            if p.shape != state[name].shape or not state[name].isfinite().all():
                raise ValueError(f'Invalid adapter tensor: {name}')
            p.copy_(state[name])
