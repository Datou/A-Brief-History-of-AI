"""学生评测：只用真实世界可得的信号（测试片段 te-/th-，seed 与训练不相交）。

1. 留出相机：输入去掉第 k 路，生成第 k 路 i 时刻画面，与真实日志图比。按相机方向分桶（前/侧/后）。
2. 未来时刻：输入 i 时刻全部传感器，生成第 k 路 i+5 帧（0.5 s 后）的画面；运动物体框区域不计分
   （位姿来自自动标注，真车也有）。
3. 模态消融：上面两项分别在 相机+雷达 / 仅相机 / 仅雷达 下跑。仅相机时留出项仍只去掉一路。
4. 环绕：固定时刻，方位 0→360° 每 15° 一张，与 GS 教师并排存 GIF —— 外推视角没有真值，只能看；
   顺带报学生与教师的 PSNR，这是自洽性，不是准确度。

指标：PSNR、SSIM（掩码内）、VGG16 感知距离（掩码按特征图分辨率降采样）。
用法: python eval.py --ckpt E:/reality-data/runs/rv1/last.pt [--root ... --every 10]
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image

from data import (CAM_H, CAM_W, LH, LW, TH, TW, crop_resize_log, ego_mat, lidar_tensor, log_target_K, moving_mask, rig_rays)
from model import RealityView, camera_rays
from sample import decode, sample

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "teacher"))
from bev_common import direction_table  # noqa: E402
from clip import Clip  # noqa: E402
from track import moving_tracks  # noqa: E402

DIR_BUCKET = {0: "front", 60: "side", -60: "side", 120: "side", -120: "side", 180: "rear"}
# (用相机, 用雷达, 雷达方位半视场；None = 360°)
MODES = {"cam+lidar": (True, True, None), "cam+front-lidar": (True, True, 60.0), "cam": (True, False, None),
         "lidar": (False, True, None)}


class VGGDist(torch.nn.Module):
    def __init__(self):
        super().__init__()
        vgg = torchvision.models.vgg16(weights=torchvision.models.VGG16_Weights.IMAGENET1K_V1).features[:23].eval()
        self.slices = torch.nn.ModuleList([vgg[:4], vgg[4:9], vgg[9:16], vgg[16:23]])
        self.register_buffer("m", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("s", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    @torch.no_grad()
    def forward(self, a, b, mask):
        x, y, d = (a - self.m) / self.s, (b - self.m) / self.s, 0.0
        for sl in self.slices:
            x, y = sl(x), sl(y)
            fx = x / (x.norm(dim=1, keepdim=True) + 1e-8)
            fy = y / (y.norm(dim=1, keepdim=True) + 1e-8)
            m = F.interpolate(mask, size=x.shape[-2:], mode="area")
            d = d + (((fx - fy) ** 2).sum(1, keepdim=True) * m).sum((1, 2, 3)) / m.sum((1, 2, 3)).clamp_min(1e-6)
        return d


def masked_psnr(a, b, m):
    mse = (((a - b) ** 2) * m).sum((1, 2, 3)) / (m.sum((1, 2, 3)) * 3).clamp_min(1e-6)
    return -10 * torch.log10(mse.clamp_min(1e-10))


def masked_ssim(a, b, m, win=11):
    g = torch.exp(-((torch.arange(win, device=a.device) - win // 2) ** 2) / (2 * 1.5 ** 2))
    g = g / g.sum()
    w = (g[:, None] @ g[None])[None, None].repeat(3, 1, 1, 1)
    f = lambda z: F.conv2d(z, w, padding=win // 2, groups=3)
    mx, my = f(a), f(b)
    sxx, syy, sxy = f(a * a) - mx ** 2, f(b * b) - my ** 2, f(a * b) - mx * my
    s = ((2 * mx * my + 1e-4) * (2 * sxy + 9e-4)) / ((mx ** 2 + my ** 2 + 1e-4) * (sxx + syy + 9e-4))
    return (s.mean(1, keepdim=True) * m).sum((1, 2, 3)) / m.sum((1, 2, 3)).clamp_min(1e-6)


def load_inputs(clip, i, tab, dev, fov_half_deg=None):
    cams = np.stack([np.asarray(Image.open(clip.image_path(i, k)).convert("RGB").resize((CAM_W, CAM_H), Image.BILINEAR))
                     for k in range(len(clip.calib))]).astype(np.float32) / 255.0
    lid = lidar_tensor(clip.range_image(i), tab, clip.lidar, fov_half_deg)
    return torch.from_numpy(cams).permute(0, 3, 1, 2)[None].to(dev), torch.from_numpy(lid)[None].to(dev)


def log_image(clip, j, k, dev):
    return torch.from_numpy(np.asarray(crop_resize_log(Image.open(clip.image_path(j, k)).convert("RGB")))).float().permute(2, 0, 1)[None].to(dev) / 255.0


@torch.no_grad()
def generate(model, vae, cams, lid, cam_keep, lidar_keep, rays_in, c2e, K, steps, cfg, seed=0):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ctx = model.enc(cams, rays_in, cam_keep, lid, lidar_keep)
        rays = camera_rays(c2e, K, TH, TW, 14, 24)
        g = torch.Generator(device=cams.device).manual_seed(seed)
        lat = sample(model, ctx, torch.zeros(len(c2e), dtype=torch.long, device=cams.device), rays, steps=steps, cfg=cfg, generator=g)
    return decode(vae, lat.float())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--root", default="E:/reality-data/clips-v1")
    ap.add_argument("--prefix", default="te-,th-")
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--cfg", type=float, default=2.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    dev = "cuda"
    out = a.out or os.path.join(os.path.dirname(a.ckpt), "eval")
    os.makedirs(out, exist_ok=True)
    model = RealityView().to(dev).eval()
    model.load_state_dict(torch.load(a.ckpt, map_location=dev)["ema"])
    from diffusers import AutoencoderKL
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", torch_dtype=torch.float16).to(dev).eval()
    vgg = VGGDist().to(dev)
    clips = [os.path.join(a.root, d) for d in sorted(os.listdir(a.root))
             if d.startswith(tuple(a.prefix.split(","))) and os.path.isfile(os.path.join(a.root, d, "autolabel.json"))]
    rows = []
    for cd in clips:
        clip = Clip(cd)
        if clip.n < 60:
            continue
        al = json.load(open(os.path.join(cd, "autolabel.json"), encoding="utf-8"))
        poses, tracks = np.array(al["poses"]), moving_tracks(al)
        tab = direction_table(clip.lidar)
        rays_in = rig_rays(clip.calib, dev)
        cal = clip.calib
        for i in range(0, clip.n - 5, a.every):
            Ei_inv = np.linalg.inv(ego_mat(poses[i]))
            for mode, (use_c, use_l, fov) in MODES.items():
                cams, lid = load_inputs(clip, i, tab, dev, fov)
                for task in ("holdout", "future"):
                    j = i if task == "holdout" else i + 5
                    for k in range(len(cal)):
                        keep = torch.full((1, len(cal)), use_c, dtype=torch.bool, device=dev)
                        if task == "holdout":
                            keep[0, k] = False
                        c2e_np = Ei_inv @ ego_mat(poses[j]) @ np.vstack([np.asarray(cal[k]["c2e"]), [0, 0, 0, 1]])
                        K_np = log_target_K(cal[k])
                        pred = generate(model, vae, cams, lid, keep, torch.tensor([use_l], device=dev), rays_in,
                                        torch.tensor(c2e_np, dtype=torch.float32, device=dev)[None],
                                        torch.tensor(K_np, device=dev)[None], a.steps, a.cfg, seed=i * 10 + k)
                        gt = log_image(clip, j, k, dev)
                        if task == "future":
                            mk = moving_mask(tracks, {i, j}, Ei_inv, c2e_np, K_np, w=TW, h=TH, scale=1.0)
                        else:
                            mk = np.ones((TH, TW), np.float32)
                        m = torch.from_numpy(mk)[None, None].to(dev)
                        rows.append({"clip": os.path.basename(cd), "frame": i, "cam": k, "dir": DIR_BUCKET[cal[k]["yaw"]],
                                     "mode": mode, "task": task, "psnr": float(masked_psnr(pred, gt, m)),
                                     "ssim": float(masked_ssim(pred, gt, m)), "vgg": float(vgg(pred, gt, m))})
                        if i == 0 and mode == "cam+lidar":
                            Image.fromarray((torch.cat([gt, pred], -1)[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)).save(
                                os.path.join(out, f"{os.path.basename(cd)}_{task}_c{k}.jpg"), quality=88)
            print(f"{os.path.basename(cd)} frame {i}: {len(rows)} 条记录", flush=True)
        orbit_gif(model, vae, clip, cd, poses, tab, rays_in, out, a.steps, a.cfg, dev)
    with open(os.path.join(out, "rows.json"), "w") as f:
        json.dump(rows, f)
    summarize(rows, out)


def summarize(rows, out):
    import collections
    agg = collections.defaultdict(list)
    for r in rows:
        agg[(r["task"], r["mode"], "all")].append(r)
        agg[(r["task"], r["mode"], r["dir"])].append(r)
    lines = ["| 任务 | 输入 | 方向 | n | PSNR↑ | SSIM↑ | VGG↓ |", "|---|---|---|---|---|---|---|"]
    for key in sorted(agg):
        rs = agg[key]
        lines.append(f"| {key[0]} | {key[1]} | {key[2]} | {len(rs)} | {np.mean([r['psnr'] for r in rs]):.2f} | "
                     f"{np.mean([r['ssim'] for r in rs]):.3f} | {np.mean([r['vgg'] for r in rs]):.3f} |")
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")


@torch.no_grad()
def orbit_gif(model, vae, clip, cd, poses, tab, rays_in, out, steps, cfg, dev, frame=None, el=35, dist=14):
    """学生环绕一圈；若有教师则并排（左教师、右学生）。没有真值，只供人眼检查几何稳定性。"""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "teacher"))
    from render import orbit_c2e  # noqa: F401  （复用同一视角参数化，见下方手写）
    frame = frame if frame is not None else clip.n // 2
    cams, lid = load_inputs(clip, frame, tab, dev)
    teacher = None
    if os.path.isfile(os.path.join(cd, "teacher", "gaussians.pt")):
        from render import load_teacher, render_view
        teacher = load_teacher(cd, dev)[0]
    frames, cons = [], []
    for az in range(0, 360, 15):
        L = np.array([0.0, 4.0, 0.7])
        ce = math.cos(math.radians(el))
        P = L + dist * np.array([ce * math.sin(math.radians(az)), -ce * math.cos(math.radians(az)), math.sin(math.radians(el))])
        z = (L - P) / np.linalg.norm(L - P); x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x); y = np.cross(z, x)
        c2e = np.eye(4); c2e[:3, 0], c2e[:3, 1], c2e[:3, 2], c2e[:3, 3] = x, y, z, P
        f = (TH / 2) / math.tan(math.radians(55) / 2)
        K = np.array([[f, 0, TW / 2], [0, f, TH / 2], [0, 0, 1]], np.float32)
        pred = generate(model, vae, cams, lid, torch.ones(1, 6, dtype=torch.bool, device=dev), torch.ones(1, dtype=torch.bool, device=dev),
                        rays_in, torch.tensor(c2e, dtype=torch.float32, device=dev)[None], torch.tensor(K, device=dev)[None], steps, cfg, seed=0)
        tile = pred[0]
        if teacher is not None:
            t_rgb, _, _ = render_view(teacher, frame, ego_mat(poses[frame]) @ c2e, 55)
            t_rgb = t_rgb.permute(2, 0, 1)
            cons.append(float(masked_psnr(pred, t_rgb[None], torch.ones(1, 1, TH, TW, device=dev))))
            tile = torch.cat([t_rgb, tile], -1)
        frames.append(Image.fromarray((tile.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)))
    p = os.path.join(out, f"orbit_{os.path.basename(cd)}.gif")
    frames[0].save(p, save_all=True, append_images=frames[1:], duration=250, loop=0)
    if cons:
        print(f"  环绕 {p}：学生-教师自洽 PSNR {np.mean(cons):.2f}（不是准确度）")


if __name__ == "__main__":
    main()
