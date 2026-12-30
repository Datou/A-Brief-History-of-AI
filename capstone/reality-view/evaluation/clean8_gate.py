"""Small per-pixel corrections for frozen eight-frame predictions. No target inputs."""
import math
import torch
from torch import nn
from torch.nn import functional as F


def rig_condition(condition, yaw_deg):
    """Express Painter's direction channels in the rotating rig's yaw frame.

    The virtual camera, Gaussian render, historical warp and mask all remain
    at the requested yaw. Only the position encoding used by Painter changes.
    """
    if not yaw_deg:
        return condition
    a = math.radians(yaw_deg)
    c, s = math.cos(a), math.sin(a)
    spatial = condition['spatial']
    rotated = spatial.clone()
    rotated[:, 0] = c * spatial[:, 0] + s * spatial[:, 1]
    rotated[:, 1] = -s * spatial[:, 0] + c * spatial[:, 1]
    return dict(condition, spatial=rotated)


def local_mean(x):
    pooled = F.avg_pool2d(x.flatten(0, 1), 3, stride=1, padding=1, count_include_pad=False)
    return pooled.view_as(x)


class Correction(nn.Module):
    """Share weights over time and pixels, without absolute clip/pose features.

    'blend' interpolates between Gaussian RGB and a local average of Painter.
    'direct' learns a bounded RGB residual from only the causal Gaussian/warp
    inputs. This control never sees Painter predictions or weights.
    """

    def __init__(self, mode, memory=False):
        super().__init__()
        if mode not in ('blend', 'direct'):
            raise ValueError(mode)
        self.mode = mode
        if memory and mode != 'direct':
            raise ValueError('Static memory is implemented for the direct head only')
        self.memory = memory
        layers = []
        channels = 16 if mode == 'blend' else (17 if memory else 10)
        for dilation in (1, 1, 2, 4, 1):
            layers.extend([nn.Conv2d(channels, 24, 3, padding=dilation, dilation=dilation),
                           nn.SiLU()])
            channels = 24
        head = nn.Conv2d(24, 1 if mode == 'blend' else (5 if memory else 4), 1)
        nn.init.zeros_(head.weight)
        nn.init.zeros_(head.bias)
        self.net = nn.Sequential(*layers, head)

    def forward(self, condition, painter=None):
        x = condition['coarse']
        coarse = x.flatten(0, 1)
        mask = condition['mask'].flatten(0, 1)
        features = [coarse, coarse - local_mean(x).flatten(0, 1), mask, condition['warp'].flatten(0, 1)]
        if self.memory:
            memory = condition['memory'].flatten(0, 1)
            features.append(memory)
        if self.mode == 'blend':
            if painter is None or painter.shape != x.shape:
                raise ValueError('Expected a matching Painter sample')
            proposal = local_mean(painter).flatten(0, 1)
            features += [proposal, (proposal - coarse).abs()]
        logits = self.net(torch.cat(features, dim=1))
        weight = logits[:, :1].sigmoid()
        delta = proposal - coarse if self.mode == 'blend' else .35 * logits[:, 1:4].tanh()
        if self.memory:
            # Let the original render remain available even at high surfel coverage.
            coarse = torch.lerp(coarse, memory[:, :3], logits[:, 4:5].sigmoid())
        return (coarse + weight * delta).clamp(0, 1).view_as(x)
