"""Align each RGB depth map to one LiDAR-anchored world BEFORE Gaussian creation.

Only one scalar per camera changes; no rays, actors or lane pixels are removed,
interpolated or replaced. The common model unit is calibrated once on training
clips to preserve the pretrained Gaussian head's numerical operating range.
"""
from contextlib import contextmanager
import math
import torch
from objective import sensor_scale


def normalize_depth(depth, measured, meters_per_unit):
    if depth.shape != measured.shape or depth.ndim != 4:
        raise ValueError('Expected matching B,V,H,W depth maps')
    if not math.isfinite(meters_per_unit) or meters_per_unit <= 0:
        raise ValueError('Positive finite shared world unit required')
    if not torch.isfinite(depth).all() or (depth <= 0).any():
        raise ValueError('Invalid predicted depth before Gaussian construction')
    scales, counts = [], []
    for batch in range(depth.shape[0]):
        view_scales, view_counts = [], []
        for view in range(depth.shape[1]):
            # Use ALL measured first returns, independently of semantic labels.
            valid = measured[batch, view].isfinite()
            count = int(valid.sum())
            if count < 64:
                raise ValueError(f'Camera {view} needs >=64 measured rays for metric geometry; got {count}')
            scale = sensor_scale(depth[batch, view][valid], measured[batch, view][valid])
            if not torch.isfinite(scale) or not 1e-4 < float(scale.detach()) < 1e4:
                raise ValueError('Invalid per-camera sensor/model scale')
            view_scales.append(scale); view_counts.append(count)
        scales.append(torch.stack(view_scales)); counts.append(view_counts)
    scales = torch.stack(scales)
    # Keep the median in the graph: arbitrary per-camera raw depth scale cancels.
    normalized = depth * (scales / meters_per_unit)[..., None, None]
    return normalized, scales, counts


@contextmanager
def before_gaussians(encoder, measured, meters_per_unit):
    state = {}

    def hook(module, inputs, output):
        if state:
            raise ValueError('Unexpected repeated depth head call')
        depth, confidence = output
        normalized, scales, counts = normalize_depth(depth.squeeze(-1), measured, meters_per_unit)
        state.update(scales=scales, counts=counts)
        return normalized[..., None], confidence

    handle = encoder.depth_head.register_forward_hook(hook)
    try:
        yield state
        if not state:
            raise ValueError('Metric geometry requires the official depth head')
    finally:
        handle.remove()
