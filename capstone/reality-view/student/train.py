"""训练 Reality View 学生模型。

用法: python train.py --root E:/reality-data/clips-v1 --out E:/reality-data/runs/rv1 [--steps 100000]
      冒烟: python train.py --root ... --out ... --steps 2000 --max-clips 3
"""
import argparse
import copy
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from data import TH, TW, RealityDataset, rig_rays
from model import RealityView, camera_rays
from sample import decode, sample
from freq_gate import band_loss, freq_weight


def to_dev(b, dev):
    return {k: v.to(dev, non_blocking=True) for k, v in b.items()}


def scene_ctx(model, b, rays_in, p_drop_cams=0.1, p_drop_lidar=0.1, train=True):
    B = b["cams"].shape[0]
    cam_keep = b["cam_keep"].clone()
    lidar_keep = torch.ones(B, dtype=torch.bool, device=cam_keep.device)
    if train:
        r = torch.rand(B, device=cam_keep.device)
        drop_c = r < p_drop_cams                          # 整组相机丢弃（逼模型只靠雷达）
        drop_l = (r >= p_drop_cams) & (r < p_drop_cams + p_drop_lidar)   # 雷达丢弃；两者不同时发生
        cam_keep &= ~drop_c[:, None]
        lidar_keep &= ~drop_l
    return model.enc(b["cams"], rays_in, cam_keep, b["lidar"], lidar_keep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="E:/reality-data/clips-v1")
    ap.add_argument("--extra-root", action="append", default=[], help="补采根目录，可重复；同一共享网络联合训练")
    ap.add_argument("--balance-clips", action="store_true", help="各片段被抽到的总概率相同，避免长片段占满训练")
    ap.add_argument("--out", default="E:/reality-data/runs/rv1")
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-clips", type=int, default=0)
    ap.add_argument("--prefixes", default="tr-,hw-", help="训练片段前缀；冒烟时可只用城市片段，如 tr-")
    ap.add_argument("--min-teacher", type=float, default=None, help="只用教师留出 PSNR >= 此值的片段（冒烟用）")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--resume", default="")
    ap.add_argument("--preview-every", type=int, default=5000)
    ap.add_argument("--log-every", type=int, default=100, help="loss 打印间隔；配对 smoke 可设小")
    # P0-A A/B：固定全部 RNG 才能让两个 arm 的 t/eps/dropout/数据顺序逐位相同。
    # 配对实验必须 --workers 0：多 worker 的 numpy RNG 从父进程 fork，无法保证可复现。
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--freq-alpha", type=float, default=1.0,
                    help="orbit 高频 loss 权重；1.0 = 关闭（与原实现逐位等价）")
    ap.add_argument("--freq-r0", type=float, default=0.12, help="低通频率半径（latent 归一化频率）")
    ap.add_argument("--freq-all-kinds", action="store_true",
                    help="默认只对 kind==0 (orbit) 降高频；给了才对全部样本生效（消融用）")
    ap.add_argument("--save-ema-only", action="store_true",
                    help="终点只存 ema + step（约 0.9 GB，A/B 用），不存 model/opt")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    if a.workers > 0 and a.freq_alpha < 1.0:
        print("警告：频率门 A/B 需要 --workers 0 才能保证数据顺序可复现", flush=True)

    prefixes = tuple(p.strip() for p in a.prefixes.split(",") if p.strip())
    if not prefixes:
        raise ValueError("至少指定一个片段前缀")
    ds = RealityDataset(a.root, prefixes=prefixes, extra_roots=a.extra_root)
    if a.min_teacher is not None:
        ok = {ci for ci, p in enumerate(ds.clips)
              if json.load(open(os.path.join(p, "teacher", "metrics.json"), encoding="utf-8"))["psnr_heldout"] >= a.min_teacher}
        ds.items = [it for it in ds.items if it[0] in ok]
    if a.max_clips:
        keep = sorted({ci for ci, _ in ds.items})[: a.max_clips]
        ds.items = [it for it in ds.items if it[0] in keep]
    active_clips = {ci for ci, _ in ds.items}
    print(f"训练集：{len(active_clips)} 个片段，{len(ds.items)} 个时刻")
    if len(ds.items) < a.bs:
        raise ValueError(f"可训练时刻 {len(ds.items)} 少于 batch size {a.bs}；先完成补采片段的教师与潜变量预处理")
    dl_gen = torch.Generator().manual_seed(a.seed)
    sampler = None
    if a.balance_clips:
        counts = np.bincount([ci for ci, _ in ds.items], minlength=len(ds.clips))
        weights = [1.0 / counts[ci] for ci, _ in ds.items]
        sampler = torch.utils.data.WeightedRandomSampler(weights, len(weights), replacement=True, generator=dl_gen)
    with open(os.path.join(a.out, "data_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(dict(clips=[p for ci, p in enumerate(ds.clips) if ci in active_clips],
                       samples=len(ds.items), balance_clips=a.balance_clips, prefixes=a.prefixes), f, indent=2)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.bs, shuffle=sampler is None, sampler=sampler, num_workers=a.workers, drop_last=True,
                                     persistent_workers=a.workers > 0, pin_memory=True, generator=dl_gen)
    model = RealityView().to(dev)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    cnn = list(model.enc.cnn.parameters())
    cnn_ids = {id(p) for p in cnn}
    opt = torch.optim.AdamW([{"params": cnn, "lr": a.lr * 0.3},
                             {"params": [p for p in model.parameters() if id(p) not in cnn_ids], "lr": a.lr}],
                            weight_decay=0.01, betas=(0.9, 0.99))
    step = 0
    if a.resume:
        ck = torch.load(a.resume, map_location=dev)
        model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"]); step = ck["step"]
    base_lrs = [g["lr"] for g in opt.param_groups]
    rays_in = rig_rays(ds.meta(ds.items[0][0])["clip"].calib, dev)
    vae = None
    log_f = open(os.path.join(a.out, "train.log"), "a", encoding="utf-8")
    t0, hist = time.time(), []
    preview_batch = None
    printed_fp = False
    while step < a.steps:
        for b in dl:
            if step >= a.steps:
                break
            b = to_dev(b, dev)
            if preview_batch is None:
                preview_batch = {k: v[:2].clone() for k, v in b.items()}
            B, T = b["lat"].shape[:2]
            x0 = b["lat"].flatten(0, 1)
            w = b["w"].flatten(0, 1)[:, None]
            si = torch.arange(B, device=dev).repeat_interleave(T)
            rays = camera_rays(b["c2e"].flatten(0, 1), b["K"].flatten(0, 1), TH, TW, 14, 24)
            t = torch.sigmoid(torch.randn(len(x0), device=dev))           # logit-normal
            eps = torch.randn_like(x0)
            xt = (1 - t)[:, None, None, None] * x0 + t[:, None, None, None] * eps
            for g, lr in zip(opt.param_groups, base_lrs):
                g["lr"] = lr * min(1.0, (step + 1) / 1000)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ctx = scene_ctx(model, b, rays_in)
                drop = torch.rand(B, device=dev) < 0.1                    # CFG：10% 场景换成无条件
                ctx = torch.where(drop[:, None, None], model.dit.null_ctx.to(ctx.dtype).expand_as(ctx), ctx)
                v = model.velocity(xt, t, rays, ctx, si)
            err = (v.float() - (eps - x0)) ** 2
            denom = (w.sum() * x0.shape[1]).clamp_min(1.0)
            if a.freq_alpha < 1.0:
                # 频域门：把空间权重 sqrt(w) 吸收进时域误差，Parseval 保证 alpha=1 时与原式等价。
                e = (v.float() - (eps - x0)) * w.sqrt()
                W_f = freq_weight(x0.shape, a.freq_alpha, a.freq_r0, dev,
                                  orbit_only=not a.freq_all_kinds, kind=b["kind"].flatten())
                loss = band_loss(e, W_f) / denom
            else:
                loss = (err * w).sum() / denom
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                d = min(0.9999, (1 + step) / (10 + step))
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(pm, 1 - d)
            kinds = b["kind"].flatten()
            if not printed_fp:
                # 配对 A/B 指纹：两个 arm 若 RNG / 数据顺序 / 起点真的一致，这一行必须逐位相同。
                fp = (f"PAIR-FP step={step} x0={float(x0.sum()):.6f} eps={float(eps.sum()):.6f} "
                      f"w={float(w.sum()):.6f} kind={kinds[:8].tolist()}")
                print(fp, flush=True)
                log_f.write(fp + "\n"); log_f.flush()
                printed_fp = True
            per_kind = [float(((err.mean((1, 2, 3)) * (kinds == k)).sum() / (kinds == k).sum().clamp_min(1)).detach())
                        for k in range(3)]
            hist.append([loss.item(), *per_kind])
            step += 1
            if step % a.log_every == 0:
                h = np.mean(hist, 0); hist = []
                msg = (f"step {step} loss {h[0]:.4f} orbit {h[1]:.4f} holdout {h[2]:.4f} nearby {h[3]:.4f} "
                       f"gn {float(gn):.2f} {(time.time() - t0) / step if not a.resume else 0:.3f}s/it")
                print(msg, flush=True); log_f.write(msg + "\n"); log_f.flush()
            if step % a.preview_every == 0 or step == a.steps:
                state = ({"ema": ema.state_dict(), "step": step} if a.save_ema_only else
                         {"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step})
                torch.save(state, os.path.join(a.out, "last.pt"))
                if vae is None:
                    from diffusers import AutoencoderKL
                    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", torch_dtype=torch.float16).to(dev).eval()
                preview(ema, vae, preview_batch, rays_in, os.path.join(a.out, f"preview_{step:06d}.jpg"))
    log_f.close()


@torch.no_grad()
def preview(model, vae, b, rays_in, path):
    """上：目标（教师伪真值或真实相机）；下：学生 EMA 采样。"""
    B, T = b["lat"].shape[:2]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ctx = scene_ctx(model, b, rays_in, train=False)
        rays = camera_rays(b["c2e"].flatten(0, 1), b["K"].flatten(0, 1), TH, TW, 14, 24)
        si = torch.arange(B, device=ctx.device).repeat_interleave(T)
        g = torch.Generator(device=ctx.device).manual_seed(0)
        lat = sample(model, ctx, si, rays, steps=30, cfg=2.0, generator=g)
    gt = decode(vae, b["lat"].flatten(0, 1))
    pr = decode(vae, lat.float())
    rows = [torch.cat(list(gt), -1), torch.cat(list(pr), -1)]
    grid = torch.cat(rows, -2).permute(1, 2, 0).cpu().numpy()
    Image.fromarray((grid * 255).astype(np.uint8)).save(path, quality=88)


if __name__ == "__main__":
    main()
