"""Synchronous calibrated RGB/LiDAR objective. No cross-time static fusion."""
import torch
from contextlib import ExitStack


def sensor_scale(predicted, measured):
    if not torch.isfinite(predicted).all() or not torch.isfinite(measured).all():
        raise ValueError('Nonfinite scale alignment samples')
    if (predicted <= 0).any() or (measured <= 0).any():
        raise ValueError('Scale alignment needs positive depths')
    # Keep this in the graph. Detaching it creates a spurious gradient along
    # global depth scale even though the aligned forward loss is scale invariant.
    return (measured / predicted).median()


def predict(model, sample):
    if getattr(model,'stable_voxel_fusion',False):
        from fusion import enable
        enable(model)
    # inference() is decorated no_grad upstream; training must use encoder directly.
    unit = getattr(model,'metric_depth_unit',None)
    calibration = None
    if unit is not None and not getattr(model,'measured_camera_geometry',False):
        raise ValueError('Metric depth geometry requires measured cameras')
    with ExitStack() as contexts:
        if getattr(model,'measured_camera_geometry',False):
            from calibrated import fixed_geometry
            contexts.enter_context(fixed_geometry(sample, unit if unit is not None else 1.))
        if unit is not None:
            from metric import before_gaussians
            calibration = contexts.enter_context(before_gaussians(model.encoder, sample['depth'], unit))
        output = model.encoder(sample['image'])
    predicted_depth = output.depth_dict['depth'].squeeze(-1)
    measured = sample['depth']
    supported = measured.isfinite() & (sample['kind'] > 0)
    if int(supported.sum()) < 64:
        raise ValueError('Insufficient measured road/actor depth')
    # Resolve the unposed model's global scale from source LiDAR, never per-object scales.
    scale = (torch.tensor(unit, device=measured.device) if unit is not None
             else sensor_scale(predicted_depth[supported], measured[supported]))
    if not torch.isfinite(scale) or not 1e-4 < float(scale.detach()) < 1e4:
        raise ValueError('Invalid sensor/model scale alignment')
    poses = output.pred_context_pose['extrinsic']
    relative = torch.linalg.inv(sample['c2e'][:, :1]) @ sample['c2e']
    h, w = sample['image'].shape[-2:]
    K = sample['K'].clone(); K[..., 0, :] /= w; K[..., 1, :] /= h
    # Keep the official observed-view rendering path. A large initial extrinsic
    # error must be constrained by calibration, not baked into appearance targets.
    decoded = model.decoder(output.gaussians, poses, output.pred_context_pose['intrinsic'],
                            torch.full((1, 2), .01, device=measured.device),
                            torch.full((1, 2), 100., device=measured.device), (h, w), 'depth')
    # Upstream RGB+D is accumulated depth, not expected (alpha-normalized) depth.
    depth = decoded.depth / decoded.alpha.clamp_min(.01) * scale
    result = dict(rgb=decoded.color, alpha=decoded.alpha, depth=depth,
                head_depth=predicted_depth * scale, relative_pose=torch.linalg.inv(poses[:, :1]) @ poses,
                relative_reference=relative, K_pred=output.pred_context_pose['intrinsic'], K_reference=K, scale=scale)
    if calibration is not None:
        result['per_camera_scale'] = calibration['scales']
    return result


def objective(pred, sample, reference):
    gt = sample['image']
    error = (pred['rgb'] - gt).abs().mean(2)
    squared = (pred['rgb'] - gt).square().mean(2)
    kind = sample['kind']
    losses, metrics = [], {}
    for cls, name, weight in [(1, 'road', 1.), (2, 'vehicle', 2.), (3, 'motorcycle', 2.), (4, 'pedestrian', 2.)]:
        mask = kind == cls
        if not mask.any():
            continue
        l1 = error[mask].mean()
        losses.append(weight * (l1 + .5 * squared[mask].mean()))
        losses.append(.1 * weight * (reference['alpha'][mask] - pred['alpha'][mask]).clamp_min(0).mean())
        edge_mask = mask[..., 1:] & mask[..., :-1]
        if edge_mask.any():
            grad_error = ((pred['rgb'][..., 1:] - pred['rgb'][..., :-1]) - (gt[..., 1:] - gt[..., :-1])).abs().mean(2)
            losses.append(.5 * weight * grad_error[edge_mask].mean())
        metrics[name + '_l1'] = float(l1.detach())
        metrics[name + '_coverage'] = float(pred['alpha'][mask].detach().mean())
    marking = (kind == 1) & (gt.min(2).values > .72) & (gt.max(2).values - gt.min(2).values < .08)
    if marking.sum() >= 8:
        losses.append(error[marking].mean())
        metrics['marking_l1'] = float(error[marking].detach().mean())
    valid = sample['depth'].isfinite() & (kind > 0)
    z = sample['depth'][valid]
    relative = (pred['head_depth'][valid] - z).abs() / z.clamp_min(1)
    # Relative shape/scale supervision plus measured free-space, without filling unknown rays.
    losses.append(.15 * relative.mean())
    rendered_error = (pred['depth'][valid] - z).abs() / z.clamp_min(1)
    losses.append(.05 * (rendered_error * pred['alpha'][valid].detach()).mean())
    free = (z - pred['depth'][valid] - .15).clamp_min(0) / z.clamp_min(1)
    losses.append(.1 * (free * pred['alpha'][valid]).mean())
    metrics['depth_relative_l1'] = float(relative.detach().mean())
    R = (pred['relative_pose'][..., :3, :3] - pred['relative_reference'][..., :3, :3]).abs().mean()
    t = (pred['relative_pose'][..., :3, 3] * pred['scale'] - pred['relative_reference'][..., :3, 3]).abs().mean()
    intrinsic = (pred['K_pred'][..., [0, 1], [0, 1]].clamp_min(1e-5).log()
                 - pred['K_reference'][..., [0, 1], [0, 1]].log()).abs().mean()
    losses.append(.05 * R + .02 * t + .05 * intrinsic)
    # Preserve the pretrained appearance of deferred buildings/sky/unknown regions.
    unknown = kind == 0
    if unknown.any():
        preservation = (pred['rgb'] - reference['rgb']).abs().mean(2)[unknown].mean()
        losses.append(.1 * preservation)
    total = sum(losses)
    metrics['loss'] = float(total.detach())
    metrics['pose_rotation_l1'] = float(R.detach())
    metrics['sensor_scale'] = float(pred['scale'].detach())
    if 'per_camera_scale' in pred:
        ratios = pred['per_camera_scale'].detach()
        metrics['raw_camera_scale_ratio'] = float(ratios.max() / ratios.min())
    return total, metrics
