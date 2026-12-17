"""Real adapter algebra, freeze, restore, disable, and optimizer continuation checks."""
import copy
import torch
from torch import nn
from adapter import LoRALinear, disabled

torch.manual_seed(91)
base = nn.Linear(13, 19)
module = LoRALinear(copy.deepcopy(base), 8, 8)
x = torch.randn(2, 7, 13)
assert torch.equal(module(x), base(x))
original = copy.deepcopy(module.base.state_dict())
opt = torch.optim.AdamW([module.a, module.b], lr=.001)
for _ in range(2):
    opt.zero_grad(); module(x).square().mean().backward()
    assert module.b.grad.isfinite().all() and module.b.grad.norm() > 0
    assert all(p.grad is None for p in module.base.parameters())
    opt.step()
assert module.a.grad.norm() > 0
assert all(torch.equal(v, original[k]) for k, v in module.base.state_dict().items())
with disabled(module):
    assert torch.equal(module(x), base(x))
assert module.enabled
clone = LoRALinear(copy.deepcopy(base), 8, 8); clone.load_state_dict(module.state_dict())
opt2 = torch.optim.AdamW([clone.a, clone.b], lr=.001); opt2.load_state_dict(copy.deepcopy(opt.state_dict()))
for net, optimizer in [(module, opt), (clone, opt2)]:
    optimizer.zero_grad(); net(x).square().mean().backward(); optimizer.step()
assert torch.equal(module.a, clone.a) and torch.equal(module.b, clone.b)
try:
    with disabled(module):
        raise RuntimeError('test restoration')
except RuntimeError:
    pass
assert module.enabled
print('PASS zero adapter, base freeze, gradients, disable restoration, exact next Adam update')
