"""Optional source visibility checks for the causal road queries only."""
import torch
import torch.nn.functional as F


@torch.no_grad()
def road_occlusion(data, stream=None, cutoff=None):
    """Reject segments crossing a detected vehicle. Optionally add nearer,
    elevated LiDAR hits in the *same* source frame. No hit is not negative evidence.
    Returns a mask over (source view, road query), in the original query order.
    """
    road = data['query_kind'] == 1
    anchor = data['anchors'][road]
    src = data['source_transform']
    ego = src[:, 1]
    world = anchor @ ego[:, :3, :3].transpose(1, 2) + ego[:, None, :3, 3]
    view = data['source_view']
    eye = view.inverse()[:, None, :3, 3]
    ray = world - eye
    hidden = torch.zeros(world.shape[:2], device=world.device, dtype=torch.bool)
    for j in (data['kind'] == 2).nonzero().flatten().tolist():
        pose = src[:, j]
        origin = (eye - pose[:, None, :3, 3]) @ pose[:, :3, :3]
        direction = ray @ pose[:, :3, :3]
        size = data['dims'][j]
        lo = size * size.new_tensor([-.5, -.5, 0])
        hi = size * size.new_tensor([.5, .5, 1])
        parallel = direction.abs() < 1e-8
        safe = direction.masked_fill(parallel, 1)
        a, b = (lo - origin) / safe, (hi - origin) / safe
        enter = torch.minimum(a, b).masked_fill(parallel, -torch.inf).amax(-1)
        leave = torch.maximum(a, b).masked_fill(parallel, torch.inf).amin(-1)
        outside = (parallel & ((origin < lo) | (origin > hi))).any(-1)
        hidden |= (enter.clamp_min(0) < leave.clamp_max(1)) & ~outside & data['source_alive'][:, j, None]
    if stream is None:
        return hidden
    h, w, K = data['height'], data['width'], data['source_K']
    frames = data['source_frames']
    assert cutoff is not None and int(frames.max()) <= cutoff
    for frame in frames.unique().tolist():
        rows = (frames == frame).nonzero().flatten()
        hits = anchor.new_tensor(stream.points(frame, cutoff)[:, :3])
        hits = hits[(hits[:, 2] > .25) & torch.isfinite(hits).all(-1)]
        if not len(hits):
            continue
        local = (view @ ego)[rows]
        def project(points):
            p = points @ local[:, :3, :3].transpose(1, 2) + local[:, None, :3, 3]
            q = p @ K.T
            u, v = (q[..., :2] / q[..., 2:].clamp_min(.01)).floor().long().unbind(-1)
            ok = (p[..., 2] > .3) & (u >= 0) & (v >= 0) & (u < w) & (v < h)
            return v.clamp(0, h-1)*w + u.clamp(0, w-1), p[..., 2], ok
        pixel, z, valid = project(hits)
        depth = z.new_full((len(rows), h*w), torch.inf)
        depth.scatter_reduce_(1, pixel, z.masked_fill(~valid, torch.inf), reduce='amin')
        # One pixel of support around an actual elevated return.
        depth = -F.max_pool2d(-depth.view(-1, 1, h, w), 3, 1, 1).view(-1, h*w)
        pixel, z, valid = project(anchor)
        hidden[rows] |= valid & (z > depth.gather(1, pixel) + .3 + .02*z)
    return hidden
