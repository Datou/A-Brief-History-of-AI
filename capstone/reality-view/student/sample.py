"""采样：rectified flow 的 Euler 积分（t: 1 -> 0），可选 CFG。"""
import torch


@torch.no_grad()
def sample(model, ctx, scene_index, rays, steps=30, cfg=2.0, generator=None, shape=(4, 28, 48)):
    n = len(scene_index)
    x = torch.randn((n, *shape), device=ctx.device, generator=generator)
    null = model.dit.null_ctx.expand(ctx.shape[0], ctx.shape[1], -1).to(ctx.dtype)
    ts = torch.linspace(1.0, 0.0, steps + 1, device=ctx.device)
    for a, b in zip(ts[:-1], ts[1:]):
        t = torch.full((n,), float(a), device=ctx.device)
        v = model.velocity(x, t, rays, ctx, scene_index)
        if cfg != 1.0:
            vu = model.velocity(x, t, rays, null, scene_index)
            v = vu + cfg * (v - vu)
        x = x + (b - a) * v
    return x


@torch.no_grad()
def decode(vae, lat):
    img = vae.decode(lat.to(vae.dtype) / vae.config.scaling_factor).sample
    return ((img.float() + 1) / 2).clamp(0, 1)
