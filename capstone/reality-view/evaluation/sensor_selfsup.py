"""Sensor-only training utilities for SceneStudent.

This module deliberately never opens a teacher_scene package or a simulator
label.  Targets are made from repeated RGB/LiDAR observations after the ego
motion in CAN has been compensated.  The utilities are also used at inference
to keep measured surfaces in front of low-confidence completion geometry.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from geometry640_scene import transform


@dataclass
class FusionStats:
    measured_pixels: int
    inferred_pixels: int
    measured_fraction: float
    mean_support: float


def measured_surface_points(scans, poses, voxel: float = .06):
    """Fuse observed LiDAR surfaces in the ego frame.

    A voxel keeps the closest, most frequently observed RGB sample.  The
    returned support is an observation count, so a later completion pass can
    use it as confidence instead of treating every point as equally reliable.
    """
    points, colors = [], []
    for scan, pose in zip(scans, poses):
        keep = scan.surface & np.isfinite(scan.range) & (scan.range > .3)
        if not keep.any():
            continue
        xyz = transform(scan.unit[keep] * scan.range[keep, None] + scan.origin, pose)
        points.append(xyz.astype(np.float32))
        colors.append(scan.color[keep].astype(np.uint8))
    if not points:
        return (np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8),
                np.zeros(0, np.uint16))
    p, c = np.concatenate(points), np.concatenate(colors)
    key = np.floor(p / voxel).astype(np.int64)
    # lexsort is deterministic and avoids a hash-table dependency in export.
    order = np.lexsort((key[:, 2], key[:, 1], key[:, 0]))
    key, p, c = key[order], p[order], c[order]
    start = np.r_[0, 1 + np.flatnonzero(np.any(key[1:] != key[:-1], axis=1))]
    end = np.r_[start[1:], len(key)]
    out_p = np.empty((len(start), 3), np.float32)
    out_c = np.empty((len(start), 3), np.uint8)
    support = np.empty(len(start), np.uint16)
    for i, (a, b) in enumerate(zip(start, end)):
        out_p[i] = np.median(p[a:b], axis=0)
        out_c[i] = np.median(c[a:b], axis=0).astype(np.uint8)
        support[i] = min(65535, b - a)
    return out_p, out_c, support


def priority_mask(observed_depth, observed_support, predicted_depth,
                  predicted_owner, tolerance=.12):
    """Select measured pixels that must survive completion rendering.

    Measured pixels win when they have repeated support and are within a small
    depth band of the candidate surface.  A distant, single noisy return does
    not punch through a closer inferred wall.
    """
    observed_depth = np.asarray(observed_depth, np.float32)
    predicted_depth = np.asarray(predicted_depth, np.float32)
    support = np.asarray(observed_support)
    measured = (support >= 1) & np.isfinite(observed_depth) & (observed_depth > .1)
    close = np.abs(observed_depth - predicted_depth) <= tolerance + .02 * observed_depth
    inferred = np.isin(predicted_owner, (7, 8))
    return measured & (close | ~inferred)


def fuse_surface_priority(observed_rgb, observed_depth, observed_support,
                          predicted_rgb, predicted_depth, predicted_owner,
                          tolerance=.12):
    """Fuse two rendered buffers while preserving reliable measured surfaces."""
    use = priority_mask(observed_depth, observed_support, predicted_depth,
                        predicted_owner, tolerance)
    rgb = np.array(predicted_rgb, copy=True)
    depth = np.array(predicted_depth, copy=True)
    owner = np.array(predicted_owner, copy=True)
    rgb[use] = np.asarray(observed_rgb)[use]
    depth[use] = np.asarray(observed_depth)[use]
    owner[use] = 7
    return rgb, depth, owner, FusionStats(
        measured_pixels=int(use.sum()),
        inferred_pixels=int((~use & np.isin(owner, (7, 8))).sum()),
        measured_fraction=float(use.mean()),
        mean_support=float(np.asarray(observed_support)[use].mean()) if use.any() else 0.,
    )


def photometric_consistency(predicted, target, seen, weight=None):
    """Robust RGB consistency on surfaces seen by a later sensor frame."""
    mask = seen.float()
    if weight is not None:
        mask = mask * weight
    err = (predicted - target).abs().mean(1, keepdim=True)
    return (err * mask).sum() / mask.sum().clamp_min(1.)


def temporal_consistency(a, b, drop=.15):
    """Consistency under camera dropout and LiDAR sparsification."""
    keep = (torch.rand_like(a[:, :1]) > drop).float()
    return ((a - b).abs() * keep).mean()


def write_fusion_preview(path, rgb, stats: FusionStats):
    """Save a diagnostic without changing the frozen evaluation artifacts."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.asarray(rgb)[:, :, ::-1])
    return dict(path=str(path), **stats.__dict__)
