"""墙面「涂抹感」诊断：不是数彩斑像素，而是反查这块墙面由什么高斯画出来。

假设（待证伪）：墙面是低视角、远距离观测的表面，优化器用**大尺度、低不透明度、
各向异性的扁片**去拟合它；从近距离/贴脸视角看就是半透明、颜色晕开的涂抹。
fit.py 里 --max-scale 默认 None，注释早就记着「16 m 大白板 / 撕裂的地毯」，
但这一项从未单独做过 A/B（之前只在 floater_fix 组合里出现，被误剪刚体掩盖）。

做法：对墙面 ROI 与同图正常建筑/道路 ROI 各做一次梯度反传，比较贡献高斯的
尺度、各向异性、opacity、obs_count、lidar_support、离地高度；并报该 ROI 的
渲染置信度均值（学生逐像素权重）与 alpha（半透明程度）。

只读日志相机 + lidar 派生量，不用仿真任意视角 GT / 外部模型。
"""
import argparse
import json
import os

import numpy as np
import torch
from PIL import Image, ImageDraw
from gsplat import rasterization

from fit import render_with_conf
from render import load_teacher
from scene import ego_to_w0, intrinsics
from ab_cars import W, H, c2e_of

DEV = "cuda"
# 归一化 (x0,y0,x1,y1)：右侧贴脸墙面 / 左侧正常建筑+路面
ROIS = {"smear_wall": (0.58, 0.12, 0.99, 0.85),
        "control_left": (0.02, 0.15, 0.35, 0.80)}
BAD_VIEW = (0.0, 12.0, 14.0, 6.6, 25.0, 55.0)


def roi_mask(shape, box):
    x0, y0, x1, y1 = box
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    return ((xx >= x0 * shape[1]) & (xx < x1 * shape[1])
            & (yy >= y0 * shape[0]) & (yy < y1 * shape[0])).astype(np.float32)


def contributors(gs, frame, V, K, mask_t):
    means, quats, scales, opac, _ = gs.world(frame)
    x = torch.zeros(len(means), 1, device=DEV, requires_grad=True)
    out, _, _ = rasterization(means, quats, scales, opac, x, V[None], K[None], W, H,
                              packed=False, near_plane=0.2, far_plane=300.0)
    (out[0, ..., 0] * mask_t).sum().backward()
    return x.grad[:, 0].detach()


def describe(gs, w, frac=0.8):
    order = torch.argsort(w, descending=True)
    cum = torch.cumsum(w[order], 0) / w.sum().clamp_min(1e-9)
    sel = order[: int((cum < frac).sum()) + 1].detach().cpu().numpy()
    p = gs.params
    s3 = torch.exp(p["scales"]).detach().cpu().numpy()[sel]
    opa = torch.sigmoid(p["opacities"]).detach().cpu().numpy()[sel]
    col = torch.sigmoid(p["colors"]).detach().cpu().numpy()[sel]
    owner = p["owner"].detach().cpu().numpy()[sel]
    ground = p["ground"].detach().cpu().numpy()[sel]
    sup = gs.support.detach().cpu().numpy()[sel]
    cnt = gs.obs_count.detach().cpu().numpy()[sel]
    mw = gs.world(0, mirror=False)[0].detach().cpu().numpy()[sel]
    lo = gs.glo.detach().cpu().numpy(); cell = float(gs.gcell)
    gmap = gs.gmap.detach().cpu().numpy()
    ij = np.clip(np.floor((mw[:, :2] - lo) / cell).astype(int), 0, np.array(gmap.shape) - 1)
    z = mw[:, 2] - gmap[ij[:, 0], ij[:, 1]]
    q = lambda ar: np.percentile(ar, [10, 50, 90]).round(3).tolist()
    aniso = s3.max(1) / s3.min(1).clip(1e-6)
    return {"n_top": len(sel),
            "scale_max_m": q(s3.max(1)), "scale_min_m": q(s3.min(1)),
            "aniso_ratio": q(aniso),
            "frac_scale_max_gt_1m": round(float((s3.max(1) > 1.0).mean()), 3),
            "frac_scale_max_gt_2m": round(float((s3.max(1) > 2.0).mean()), 3),
            "frac_aniso_gt_10": round(float((aniso > 10).mean()), 3),
            "opacity": q(opa), "frac_opacity_lt_0.3": round(float((opa < 0.3).mean()), 3),
            "color_spread": q(col.max(1) - col.min(1)),
            "lidar_support": q(sup), "obs_count": q(cnt),
            "z_above_ground": q(z),
            "dynamic_frac": round(float((owner >= 0).mean()), 3),
            "ground_frac": round(float((ground > 0.5).mean()), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--name", default="_mg_base")
    ap.add_argument("--aware", type=int, default=0)
    ap.add_argument("--frame", type=int, default=104)
    ap.add_argument("--views", default="0,12,14,6.6,25,55;0,10,10,0,18,60")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "out", "check", "smear_diag.jpg")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    gs, sc = load_teacher(a.clip, name=a.name, class_aware=bool(a.aware))
    gs.geo_check, gs.conf_fix = True, False
    views = [tuple(float(x) for x in s.split(",")) for s in a.views.split(";")]
    report = {"clip": os.path.basename(a.clip), "name": a.name, "frame": a.frame,
              "rois": ROIS, "views": [], "image": out}
    # 三列：RGB+ROI / 置信度（低值标红） / 低置信挖空后「学生实际会学到的 target」
    canvas = Image.new("RGB", (W * 3, (H + 26) * len(views)), (18, 18, 18))
    d = ImageDraw.Draw(canvas)
    for vi, v in enumerate(views):
        az, el, dist, lx, ly, fov = v
        c2e, _ = c2e_of(az, el, dist, lx, ly, fov)
        c2w = torch.from_numpy(ego_to_w0(sc.poses[a.frame]) @ c2e).float().to(DEV)
        K = torch.from_numpy(intrinsics(W, H, fov)).to(DEV)
        V = torch.linalg.inv(c2w)
        with torch.no_grad():
            rgb, conf, depth, alpha = render_with_conf(
                gs, a.frame, c2w, K, W, H, gs.obs_count, gs.support, gs.obs_el)
        arr = rgb.clamp(0, 1).cpu().numpy()
        conf_n, alpha_n = conf.cpu().numpy(), alpha.cpu().numpy()
        entry = {"view": list(v), "roi_stats": {}}
        for rname, box in ROIS.items():
            m = roi_mask(arr.shape[:2], box)
            mt = torch.from_numpy(m).to(DEV)
            w = contributors(gs, a.frame, V, K, mt)
            st = describe(gs, w)
            st["mean_conf"] = round(float((conf_n * m).sum() / m.sum()), 3)
            st["mean_alpha"] = round(float((alpha_n * m).sum() / m.sum()), 3)
            st["frac_alpha_lt_0.7"] = round(float(((alpha_n < 0.7) * m).sum() / m.sum()), 3)
            st["frac_conf_lt_0.5"] = round(float(((conf_n < 0.5) * m).sum() / m.sum()), 3)
            entry["roi_stats"][rname] = st
            print(f"view{vi+1} {rname} " + json.dumps(st, ensure_ascii=False), flush=True)
        report["views"].append(entry)
        # 左：RGB + ROI 框；右：alpha 灰度（越暗越半透明）
        im = Image.fromarray(np.uint8(arr.clip(0, 1) * 255))
        dr = ImageDraw.Draw(im)
        for rname, box in ROIS.items():
            col = (255, 60, 60) if rname == "smear_wall" else (60, 255, 60)
            dr.rectangle([box[0] * W, box[1] * H, box[2] * W, box[3] * H], outline=col, width=2)
            dr.text((box[0] * W + 4, box[1] * H + 4), rname, fill=col)
        # 置信度：灰度 + 低于 0.5 的区域标红（学生逐像素权重低于此即视为不可信）
        cg = np.repeat(np.uint8(conf_n.clip(0, 1) * 255)[..., None], 3, -1)
        low = conf_n < 0.5
        cg[low] = [255, 60, 60]
        conf_im = Image.fromarray(cg)
        # 挖空预览：低置信像素不进学生 RGB 监督（这里用中性灰占位，仅作可视化）
        keep = arr.copy()
        keep[low] = np.array([0.13, 0.13, 0.15], np.float32)
        keep_im = Image.fromarray(np.uint8(keep.clip(0, 1) * 255))
        y = vi * (H + 26)
        d.text((6, y + 5), f"view {vi+1}: az={az:g} el={el:g} d={dist:g} look=({lx:g},{ly:g})",
               fill=(210, 210, 210))
        d.text((W + 6, y + 5), "confidence (red = conf<0.5)", fill=(210, 210, 210))
        d.text((2 * W + 6, y + 5), "target after dropping conf<0.5 (gray = no RGB target)",
               fill=(210, 210, 210))
        canvas.paste(im, (0, y + 26))
        canvas.paste(conf_im, (W, y + 26))
        canvas.paste(keep_im, (2 * W, y + 26))
    canvas.save(out, quality=92)
    with open(out.replace(".jpg", ".json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()
