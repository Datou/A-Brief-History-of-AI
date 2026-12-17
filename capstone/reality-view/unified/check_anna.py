"""Compare loss and gradients to pinned upstream; check sparse source sampling."""
import importlib.util
from pathlib import Path

import torch

from anna import EncoderActivations, alignment_loss, sample_nodes
from model import Reconstructor


def main():
    torch.set_num_threads(2)
    spec = importlib.util.spec_from_file_location('upstream_anna', Path(__file__).parent / 'third_party/anna/regularisers.py')
    upstream = importlib.util.module_from_spec(spec); spec.loader.exec_module(upstream)
    torch.manual_seed(7)
    x = torch.randn(1, 2, 1400, 64, requires_grad=True)
    torch.manual_seed(123)
    expected = upstream.anna_loss(x, [128, 5]).sum()
    actual = alignment_loss([x[0, 0], x[0, 1]], torch.Generator().manual_seed(123))
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
    a = torch.autograd.grad(actual, x, retain_graph=True)[0]
    b = torch.autograd.grad(expected, x)[0]
    torch.testing.assert_close(a, b, atol=1e-7, rtol=2e-5)
    for n in (2, 7):
        layers = [torch.zeros(n, 64, requires_grad=True) for _ in range(2)]
        loss = alignment_loss(layers, torch.Generator().manual_seed(2))
        loss.backward()
        assert torch.isfinite(loss) and all(h.grad.isfinite().all() for h in layers)
    try:
        alignment_loss([torch.zeros(1, 8)], torch.Generator(), ks=(1,))
    except ValueError:
        pass
    else:
        raise AssertionError('Singleton batch must reject')
    raw = dict(kind=torch.tensor([0, 1, 2, 2, 3, 4]),
               group=torch.tensor([0] * 400 + [1] * 400 + [2] * 400 + [3] * 400 + [4] * 3 + [5] * 2))
    selected = sample_nodes(raw, 91)
    assert torch.equal(selected, sample_nodes(raw, 91))
    kinds = raw['kind'][raw['group'][selected]]
    assert (kinds == 0).sum() == 0 and (kinds == 1).sum() == 128 and (kinds == 2).sum() == 128
    assert int((raw['group'][selected] == 2).sum()) == 64
    assert int((raw['group'][selected] == 3).sum()) == 64
    assert int((kinds == 3).sum()) == 3 and int((kinds == 4).sum()) == 2
    model = Reconstructor()
    capture = EncoderActivations(model)
    model.encoder(torch.zeros(4, 12))
    assert len(capture.values) == 2
    capture.close()
    assert not model.encoder[1]._forward_hooks and not model.encoder[3]._forward_hooks
    print('PASS upstream loss+gradient parity; sparse/constant/singleton cases; class/instance balance; temporary hook cleanup')


if __name__ == '__main__':
    main()
