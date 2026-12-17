"""Scale alignment gradients must match finite differences and respect scale gauge."""
import torch
from objective import sensor_scale

torch.set_default_dtype(torch.float64)
depth = torch.tensor([1.1, 2.3, 4.2, 6.7, 8.9], requires_grad=True)
measured = torch.tensor([3.4, 7.8, 10.5, 20.3, 25.7])

def aligned_loss(d):
    return ((sensor_scale(d, measured) * d - measured) / measured).square().mean()

assert torch.autograd.gradcheck(aligned_loss, (depth,), eps=1e-6, atol=1e-5, rtol=1e-4)
gradient, = torch.autograd.grad(aligned_loss(depth), depth)
assert abs(float((gradient @ depth).detach())) < 1e-10
for factor in (.01, .3, 7., 100.):
    assert torch.allclose(aligned_loss(depth * factor), aligned_loss(depth), atol=1e-12)

# Reproduce the former bug: same forward value but a nonzero global-scale gradient.
bad_scale = sensor_scale(depth, measured).detach()
bad_loss = ((bad_scale * depth - measured) / measured).square().mean()
bad_gradient, = torch.autograd.grad(bad_loss, depth)
assert abs(float((bad_gradient @ depth).detach())) > 1e-4
for values in (torch.zeros(5), torch.full((5,), float('inf')), -torch.ones(5)):
    try:
        sensor_scale(values, measured)
    except ValueError:
        continue
    raise AssertionError('Invalid depth was accepted')
print('PASS finite differences, global-scale gradient invariance, old-bug reproduction, invalid depth rejection')
