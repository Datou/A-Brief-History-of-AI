"""Full source RGB + calibrated query geometry; target sensors remain separate.

Road/actor output queries are NOT copies of LiDAR points. Existing sensor-derived
tracks provide coarse motion/dimensions, and source ground fits provide height.
Fixed context is explicitly retained only until the building branch is trained.
"""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from data import Clip, ego_to_w0


@lru_cache(maxsize=40)
def metadata(path):
    return json.loads((Path(path) / 'autolabel.json').read_text(encoding='utf-8'))


def road_queries():
    pieces = []
    for step, bounds in [(.2, (-12, 12, -12, 24)), (.5, (-24, 24, -18, 48))]:
        x0, x1, y0, y1 = bounds
        y, x = np.meshgrid(np.arange(y0 + step / 2, y1, step), np.arange(x0 + step / 2, x1, step), indexing='ij')
        xy = np.stack([x.ravel(), y.ravel()], -1)
        if step == .5:
            xy = xy[~((abs(xy[:, 0]) < 12) & (xy[:, 1] > -12) & (xy[:, 1] < 24))]
        pieces.append((xy, np.full(len(xy), step)))
    return np.concatenate([x for x, _ in pieces]), np.concatenate([s for _, s in pieces])


def actor_queries(n=12):
    values = np.linspace(-.5 + .5 / n, .5 - .5 / n, n)
    a, b = np.meshgrid(values, values, indexing='ij')
    xyz, normal, scales, quats = [], [], [], []
    for axis in range(3):
        other = [i for i in range(3) if i != axis]
        for sign in (-1., 1.):
            p = np.zeros((n*n, 3), np.float32); p[:, axis] = sign * .5
            p[:, other[0]] = a.ravel(); p[:, other[1]] = b.ravel(); p[:, 2] += .5
            direction = np.zeros_like(p); direction[:, axis] = sign
            q = np.array([1., 0., 0., 0.], np.float32)
            if axis == 0: q = np.array([2**-.5, 0., sign * 2**-.5, 0.], np.float32)
            elif axis == 1: q = np.array([2**-.5, -sign * 2**-.5, 0., 0.], np.float32)
            elif sign < 0: q = np.array([0., 1., 0., 0.], np.float32)
            # Local covariance x/y axes after rotation: X-face=(-Z,Y), Y-face=(X,Z).
            tangents = [2, 1] if axis == 0 else ([0, 2] if axis == 1 else [0, 1])
            xyz.append(p); normal.append(direction)
            scales.append(np.array(tangents)); quats.append(np.tile(q, (n*n, 1)))
    return np.concatenate(xyz), np.concatenate(normal), scales, np.concatenate(quats)


def prepare(raw, image_size=(320,192), actor_resolution=12):
    width,height=image_size
    assert width>0 and height>0 and actor_resolution>=4
    clip = Clip(raw['clip']); poses = metadata(raw['clip'])['poses']
    ego = ego_to_w0(poses[raw['frame']]).astype(np.float32)
    kinds = raw['kind'].numpy(); actors = np.flatnonzero(kinds >= 2)
    old_groups = [0, *actors.tolist()]
    new_kind = np.array([0, 1, *kinds[actors].tolist()], np.int64)
    transforms = np.stack([np.eye(4), ego, *[raw['transform'][g].numpy() for g in actors]]).astype(np.float32)
    dims = np.array([[48., 66., 1.], [48., 66., 1.], *[raw['dims'][g].numpy() for g in actors]], np.float32)
    xy, steps = road_queries()
    ground_nodes = np.flatnonzero(kinds[raw['group'].numpy()] == 1)
    ground_world = raw['xyz'][ground_nodes].numpy() + raw['transform'][raw['group'][ground_nodes], :3, 3].numpy()
    ground_local = (ground_world - ego[:3, 3]) @ ego[:3, :3]
    # Source-only robust plane is an uncertain initialization, not a rasterized point map.
    A = np.c_[ground_local[:, :2], np.ones(len(ground_local))]
    fit = np.linalg.lstsq(A, ground_local[:, 2], rcond=None)[0]
    residual = abs(A @ fit - ground_local[:, 2]); good = residual < max(.08, float(np.median(residual)) * 3)
    if good.sum() >= 16: fit = np.linalg.lstsq(A[good], ground_local[good, 2], rcond=None)[0]
    anchors = [np.c_[xy, np.c_[xy, np.ones(len(xy))] @ fit].astype(np.float32)]
    groups = [np.ones(len(xy), np.int64)]
    scales = [np.c_[steps * .55, steps * .55, np.full(len(steps), .015)].astype(np.float32)]
    normals = [np.tile([0., 0., 1.], (len(xy), 1)).astype(np.float32)]
    quats = [np.tile([1., 0., 0., 0.], (len(xy), 1)).astype(np.float32)]
    codes = [np.zeros(len(xy), np.int64)]
    template, normal, tangent_axes, quat = actor_queries(actor_resolution)
    for index, old in enumerate(actors, 2):
        size = raw['dims'][old].numpy()
        anchors.append(template * size); groups.append(np.full(len(template), index, np.int64))
        s = []
        for axes in tangent_axes:
            s.append(np.tile([size[axes[0]] / actor_resolution * .55, size[axes[1]] / actor_resolution * .55, .015], (actor_resolution**2, 1)))
        scales.append(np.concatenate(s).astype(np.float32)); normals.append(normal); quats.append(quat)
        codes.append(np.arange(len(template), dtype=np.int64) + 1)
    anchors, groups = np.concatenate(anchors), np.concatenate(groups)
    frames = [max(f for f in raw['source_frames'] if f < raw['frame']), min(f for f in raw['source_frames'] if f > raw['frame'])]
    for old in actors:
        if not any(raw['actor_source_alive'][old,raw['source_frames'].index(f)] for f in frames):
            alive=[f for k,f in enumerate(raw['source_frames']) if raw['actor_source_alive'][old,k]]
            if alive: frames.append(min(alive,key=lambda f:abs(f-raw['frame'])))
    frames=sorted(set(frames))
    images, views, component_T, depths, component_alive = [], [], [], [], []
    K = raw['K'].numpy().copy(); K[0] *= width / raw['width']; K[1] *= height / raw['height']
    source_inputs = []
    for frame in frames:
        source_index = raw['source_frames'].index(frame)
        source_pose = ego_to_w0(poses[frame])
        Ts = transforms.copy()
        alive=np.ones(len(new_kind),bool)
        for index, old in enumerate(actors, 2):
            alive[index]=bool(raw['actor_source_alive'][old,source_index])
            if raw['actor_source_alive'][old, source_index]:
                Ts[index] = raw['actor_source_transform'][old, source_index].numpy()
        points = clip.points(frame)[:, :3]
        points = points @ source_pose[:3, :3].T + source_pose[:3, 3]
        for cam, calibration in enumerate(clip.calib):
            view = np.linalg.inv(source_pose @ np.vstack([calibration['c2e'], [0, 0, 0, 1]])).astype(np.float32)
            p = points @ view[:3, :3].T + view[:3, 3]
            uv = p @ K.T; uv = uv[:, :2] / np.maximum(uv[:, 2:], 1e-6)
            valid = (p[:, 2] > .3) & (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
            d = np.full(height*width, np.inf, np.float32)
            u, v = uv[valid].astype(int).T; np.minimum.at(d, v*width + u, p[valid, 2])
            images.append(np.asarray(Image.open(clip.image_path(frame, cam)).convert('RGB').resize((width,height), Image.Resampling.BILINEAR)).copy())
            views.append(view); component_T.append(Ts); depths.append(d.reshape(height,width));component_alive.append(alive)
            source_inputs.append([frame,cam])
    # Actual target ray endpoints/origin: no camera-pixel backprojection approximation.
    returns = clip.points(raw['frame']); keep = (returns[:, 3] > 1) & (returns[:, 3] < 48)
    returns = returns[keep]; endpoints = returns[:, :3] @ ego[:3, :3].T + ego[:3, 3]
    origin_ego = np.array([0., clip.lidar['mountAhead'], clip.lidar['mountHeight']])
    origin = origin_ego @ ego[:3, :3].T + ego[:3, 3]
    labels = np.zeros(len(returns), np.int64)
    for observed in raw['targets']:
        view = observed['view'].numpy(); p = endpoints @ view[:3,:3].T + view[:3,3]
        uv = p @ raw['K'].numpy().T; uv = uv[:,:2] / np.maximum(uv[:,2:], 1e-6)
        valid = (p[:,2]>.3)&(uv[:,0]>=0)&(uv[:,0]<raw['width'])&(uv[:,1]>=0)&(uv[:,1]<raw['height'])
        ids = np.flatnonzero(valid); u,v=uv[ids].astype(int).T
        take=labels[ids]==0; labels[ids[take]]=observed['kind'].numpy()[v[take],u[take]]
    chosen = []
    for cls in (1,2,3,4):
        ids = np.flatnonzero(labels == cls)
        if len(ids): chosen.extend(ids[np.linspace(0,len(ids)-1,min(128,len(ids))).astype(int)].tolist())
    chosen = np.asarray(chosen, np.int64)
    fixed = raw['group'] == 0
    data = dict(anchors=torch.from_numpy(anchors), query_group=torch.from_numpy(groups),
                query_kind=torch.from_numpy(new_kind[groups]), query_code=torch.from_numpy(np.concatenate(codes)),
                base_scales=torch.from_numpy(np.concatenate(scales)), base_quats=torch.from_numpy(np.concatenate(quats)),
                normal=torch.from_numpy(np.concatenate(normals)), kind=torch.from_numpy(new_kind), dims=torch.from_numpy(dims),
                transform=torch.from_numpy(transforms), source_image=torch.from_numpy(np.stack(images)),
                source_view=torch.from_numpy(np.stack(views)), source_transform=torch.from_numpy(np.stack(component_T)),
                source_alive=torch.from_numpy(np.stack(component_alive)),
                source_depth=torch.from_numpy(np.stack(depths)), source_K=torch.from_numpy(K),
                context_xyz=raw['xyz'][fixed], context_rgb=raw['rgb'][fixed], context_spacing=raw['spacing'][fixed],
                K=raw['K'],width=raw['width'],height=raw['height'],sky_rgb=raw['sky_rgb'],
                ray_end=torch.from_numpy(endpoints[chosen].astype(np.float32)), ray_origin=torch.from_numpy(origin.astype(np.float32)),
                ray_kind=torch.from_numpy(labels[chosen]), ray_sigma=torch.from_numpy((.025+.002*returns[chosen,3]).astype(np.float32)))
    # Targets/rays only enter the objective; the model never reads these ray_* fields.
    return data, dict(source_inputs=source_inputs, source_frames=frames, target_frame=raw['frame'],
                      road_queries=len(xy), actor_queries=len(template)*len(actors), ground_plane=fit.tolist())


def device(data, where='cuda'):
    return {k:(v.to(where) if torch.is_tensor(v) else v) for k,v in data.items()}
