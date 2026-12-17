"""P0-A 盲评出图：两个 arm 在**完全相同**的视角 / 输入 / 采样噪声下生成，只标 COL A / COL B。

映射与所有裸数字只写进同名 .json；图上不出现 arm 名、不出现指标。
先做视觉判断再解盲（沿用本项目口径）。

用法:
  python ab_orbit_blind.py --a <baseline_ema.pt> --b <freq_gate_ema.pt> --out <dir>
"""
import argparse
import json
import math
import os
import random

import numpy as np
import torch
from PIL import Image, ImageDraw

from data import TH, TW, K_of, log_target_K, rig_rays
from eval import generate, load_inputs, log_image, masked_psnr
from model import RealityView

from bev_common import direction_table
from clip import Clip

DEV = "cuda"
CLIP = "E:/reality-data/clips-v1/te-9511-city"
FRAMES = [40, 104]
ELS = [15, 35, 60]
AZ, DIST, FOV = 0.0, 14.0, 55.0
PW, PH = 384, 224
SEED = 20261127
STEPS, CFG = 30, 2.0


def orbit_c2e(el, az=AZ, dist=DIST, la=6.0):
    L = np.array([0.0, la, 0.7])
    ce = math.cos(math.radians(el))
    P = L + dist * np.array([ce * math.sin(math.radians(az)), -ce * math.cos(math.radians(az)), math.sin(math.radians(el))])
    z = (L - P) / np.linalg.norm(L - P)
    x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, y, z, P
    return M


def load_arm(path):
    m = RealityView().to(DEV).eval()
    ck = torch.load(path, map_location=DEV)
    m.load_state_dict(ck["ema"])
    return m, int(ck.get("step", -1))


def to_img(t):
    return Image.fromarray((t[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)).resize((PW, PH))


def dark_frag(rgb):
    """辅助量（不作判据）：近黑低饱和像素占比，粗略对应 GS 黑破碎块。"""
    x = np.asarray(rgb, np.float32) / 255.0
    lum, sat = x.mean(-1), x.max(-1) - x.min(-1)
    return round(float(((lum < 0.16) & (sat < 0.22)).mean()), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="arm A 的 ema ckpt")
    ap.add_argument("--b", required=True, help="arm B 的 ema ckpt")
    ap.add_argument("--out", default=None)
    ap.add_argument("--clip", default=CLIP)
    a = ap.parse_args()
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = a.out or os.path.join(base, "out", "check", "p0a")
    os.makedirs(out, exist_ok=True)

    from diffusers import AutoencoderKL
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", torch_dtype=torch.float16).to(DEV).eval()
    clip = Clip(a.clip)
    tab = direction_table(clip.lidar)
    rays_in = rig_rays(clip.calib, DEV)
    arms = [load_arm(a.a), load_arm(a.b)]
    flip = random.Random(SEED).random() < 0.5
    # flip=True 时 COL A = arm B（freq-gate），COL B = arm A（baseline）
    col_arm = [1, 0] if flip else [0, 1]
    labels = {"COL A": "freq_gate" if flip else "baseline",
              "COL B": "baseline" if flip else "freq_gate"}

    K_hi = torch.tensor(K_of(TW, TH, FOV), device=DEV, dtype=torch.float32)[None]
    rep = {"clip": os.path.basename(a.clip), "frames": FRAMES, "els": ELS,
           "az": AZ, "dist": DIST, "fov": FOV, "sample_steps": STEPS, "cfg": CFG,
           "seed": SEED, "blind_mapping": labels,
           "arm_steps": [arms[0][1], arms[1][1]],
           "views": [], "holdout": {}}

    for fr in FRAMES:
        cams, lid = load_inputs(clip, fr, tab, DEV)
        rows = []
        for el in ELS:
            c2e = torch.tensor(orbit_c2e(el), device=DEV, dtype=torch.float32)[None]
            keep = torch.ones(1, 6, dtype=torch.bool, device=DEV)
            lkeep = torch.ones(1, dtype=torch.bool, device=DEV)
            preds = []
            for m, _ in arms:
                p = generate(m, vae, cams, lid, keep, lkeep, rays_in, c2e, K_hi,
                             STEPS, CFG, seed=1000 + fr + el)
                preds.append(p)
            imgs = [to_img(preds[j]) for j in col_arm]
            entry = {"frame": fr, "el": el,
                     "dark_frag": {"COL A": dark_frag(imgs[0]), "COL B": dark_frag(imgs[1])}}
            rep["views"].append(entry)
            rows.append((f"f{fr} el={el}", imgs))
        HEAD = 26
        cv = Image.new("RGB", (PW * 2, HEAD + (PH + 26) * len(rows)), (18, 18, 18))
        d = ImageDraw.Draw(cv)
        d.text((8, 5), "COL A", fill=(220, 220, 220))
        d.text((PW + 8, 5), "COL B", fill=(220, 220, 220))
        for r, (title, imgs) in enumerate(rows):
            y = HEAD + r * (PH + 26)
            d.text((8, y + 5), title, fill=(150, 150, 150))
            d.text((PW + 8, y + 5), title, fill=(150, 150, 150))
            cv.paste(imgs[0], (0, y + 26))
            cv.paste(imgs[1], (PW, y + 26))
        p = os.path.join(out, f"p0a_blind_f{fr}.jpg")
        cv.save(p, quality=92)
        print("saved", p, flush=True)

    # A3：低视角真实相机留出重建，两 arm 同噪声
    fr = 40
    cams, lid = load_inputs(clip, fr, tab, DEV)
    rows = []
    for k in (0, 2):
        cal = clip.calib[k]
        c2e = torch.tensor(np.vstack([np.asarray(cal["c2e"]), [0, 0, 0, 1]]), device=DEV, dtype=torch.float32)[None]
        K = torch.tensor(log_target_K(cal), device=DEV, dtype=torch.float32)[None]
        keep = torch.ones(1, 6, dtype=torch.bool, device=DEV); keep[0, k] = False
        lkeep = torch.ones(1, dtype=torch.bool, device=DEV)
        gt = log_image(clip, fr, k, DEV)
        m = torch.ones(1, 1, TH, TW, device=DEV)
        preds, ps = [], []
        for mm, _ in arms:
            p = generate(mm, vae, cams, lid, keep, lkeep, rays_in, c2e, K, STEPS, CFG, seed=2000 + k)
            preds.append(p)
            ps.append(round(float(masked_psnr(p, gt, m)[0]), 3))
        imgs = [to_img(preds[j]) for j in col_arm]
        rep["holdout"][f"cam{k}"] = {"psnr": {"COL A": ps[col_arm[0]], "COL B": ps[col_arm[1]]},
                                     "gt_psnr": round(float(masked_psnr(gt, gt, m)[0]), 3)}
        rows.append((f"holdout cam{k}", imgs))
    HEAD = 26
    cv = Image.new("RGB", (PW * 2, HEAD + (PH + 26) * len(rows)), (18, 18, 18))
    d = ImageDraw.Draw(cv)
    d.text((8, 5), "COL A", fill=(220, 220, 220))
    d.text((PW + 8, 5), "COL B", fill=(220, 220, 220))
    for r, (title, imgs) in enumerate(rows):
        y = HEAD + r * (PH + 26)
        d.text((8, y + 5), title, fill=(150, 150, 150))
        d.text((PW + 8, y + 5), title, fill=(150, 150, 150))
        cv.paste(imgs[0], (0, y + 26))
        cv.paste(imgs[1], (PW, y + 26))
    cv.save(os.path.join(out, "p0a_blind_holdout.jpg"), quality=92)
    with open(os.path.join(out, "p0a_blind.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    print("saved", os.path.join(out, "p0a_blind.json"), flush=True)


if __name__ == "__main__":
    main()
