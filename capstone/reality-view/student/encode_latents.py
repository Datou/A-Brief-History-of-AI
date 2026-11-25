"""预编码学生目标的 SD-VAE 潜变量（训练时不再跑 VAE 编码器）。

每个片段写 <片段>/student_latents.npz：
  orbit [n_orbit, 4, 28, 48]   教师轨道视角（顺序同 teacher/orbit.json 的 views）
  cams  [n_frames, 6, 4, 28, 48] 日志相机（裁到 480x280 再缩到 384x224）
fp16 存储，已乘 VAE scaling_factor。

用法: python encode_latents.py <片段根目录> [--prefix tr-,hw-,te-,th-]
"""
import argparse
import json
import os

import numpy as np
import torch
from diffusers import AutoencoderKL
from PIL import Image

from data import crop_resize_log

VAE_ID = "stabilityai/sd-vae-ft-mse"


@torch.no_grad()
def encode(vae, imgs, bs=48):
    out = []
    for s in range(0, len(imgs), bs):
        x = torch.from_numpy(np.stack(imgs[s:s + bs])).cuda().permute(0, 3, 1, 2).half() / 127.5 - 1
        out.append((vae.encode(x).latent_dist.mean * vae.config.scaling_factor).cpu().numpy().astype(np.float16))
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--prefix", default="tr-,hw-,te-,th-")
    a = ap.parse_args()
    vae = AutoencoderKL.from_pretrained(VAE_ID, torch_dtype=torch.float16).cuda().eval()
    for d in sorted(os.listdir(a.root)):
        p = os.path.join(a.root, d)
        if not d.startswith(tuple(a.prefix.split(","))) or os.path.isfile(os.path.join(p, "student_latents.npz")):
            continue
        if not os.path.isfile(os.path.join(p, "teacher", "orbit.json")):
            continue
        with open(os.path.join(p, "index.json"), encoding="utf-8") as f:
            idx = json.load(f)
        with open(os.path.join(p, "teacher", "orbit.json"), encoding="utf-8") as f:
            views = json.load(f)["views"]
        orbit = encode(vae, [np.asarray(Image.open(os.path.join(p, v["img"])).convert("RGB")) for v in views])
        cam_imgs = [np.asarray(crop_resize_log(Image.open(os.path.join(p, im)).convert("RGB")))
                    for fr in idx["frames"] for im in fr["imgs"]]
        cams = encode(vae, cam_imgs).reshape(len(idx["frames"]), len(idx["frames"][0]["imgs"]), 4, 28, 48)
        np.savez(os.path.join(p, "student_latents.npz"), orbit=orbit, cams=cams)
        print(d, orbit.shape, cams.shape)


if __name__ == "__main__":
    main()
