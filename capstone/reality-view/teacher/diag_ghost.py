"""白色鬼影诊断：哪些高斯构成了鬼影、它们是什么、是被哪些训练画面"染"出来的。

步骤：
  1. 在给定轨道视角里，按亮度/饱和度圈出路面上的白色鬼影像素（只看画面下 2/3，避开天空和楼顶）。
  2. 梯度技巧找贡献者：渲染一个可求导的逐高斯零特征，对鬼影像素求和反传，梯度 = 每个高斯在鬼影像素上的混合权重。
     取累计贡献 80% 的那批高斯，报告它们的类别（静态/运动刚体）、高度、尺度、不透明度、雷达佐证、观测次数。
  3. 反查训练视角：对每个训练视角渲染"只有这批高斯"的覆盖图，覆盖处的真实像素平均颜色 —— 如果有一批视角里
     那里是白色（车），说明是被过路车染的；再看那几帧那个位置有没有轨迹框（漏跟踪还是框没盖住）。
只读教师和片段日志，不读审计真值。

用法: python diag_ghost.py <片段> <orbit.json 里的视角序号> [x0,y0,x1,y1]
"""
import json
import math
import os
import sys

import numpy as np
import torch
from PIL import Image
from gsplat import rasterization

from render import TH, TW, load_teacher
from scene import ego_to_w0, intrinsics
from track import boxes_at


def main():
    d, vi = sys.argv[1], int(sys.argv[2])
    gs, sc = load_teacher(d)
    v = json.load(open(os.path.join(d, "teacher", "orbit.json"), encoding="utf-8"))["views"][vi]
    frame = v["frame"]
    c2w = torch.from_numpy(ego_to_w0(sc.poses[frame]) @ np.vstack([np.array(v["c2e"]), [0, 0, 0, 1]])).float().cuda()
    K = torch.from_numpy(intrinsics(TW, TH, v["fovY"])).cuda()
    V = torch.linalg.inv(c2w)
    means, quats, scales, opac, cols = gs.world(frame)
    with torch.no_grad():
        out, alpha, _ = rasterization(means, quats, scales, opac, cols, V[None], K[None], TW, TH, packed=False)
    img = out[0].clamp(0, 1)
    lum = img.mean(-1)
    sat = img.max(-1).values - img.min(-1).values
    mask = (lum > 0.75) & (sat < 0.12)
    mask[: TH // 3] = False
    if len(sys.argv) > 3:
        # 指定矩形 x0,y0,x1,y1（像素）：只看这一块里偏亮的像素。自动阈值会把真实车道线一起圈进来
        x0, y0, x1, y1 = map(int, sys.argv[3].split(","))
        box = torch.zeros_like(mask)
        box[y0:y1, x0:x1] = True
        mask = box & (lum > 0.55)
    print(f"视角 {vi}（帧 {frame}, 俯角 {v['el']}°）：鬼影像素 {int(mask.sum())}")
    x = torch.zeros(len(means), 1, device="cuda", requires_grad=True)
    o2, _, _ = rasterization(means, quats, scales, opac, x, V[None], K[None], TW, TH, packed=False)
    (o2[0, ..., 0] * mask).sum().backward()
    w = x.grad[:, 0].clone()
    order = torch.argsort(w, descending=True)
    cum = torch.cumsum(w[order], 0) / w.sum().clamp_min(1e-9)
    top = order[: int((cum < 0.8).sum()) + 1]
    owner = gs.params["owner"][top].long()
    z = means[top, 2]
    sc_max = scales[top].max(-1).values
    sc_min = scales[top].min(-1).values
    print(f"贡献 80% 的高斯：{len(top)} 个；其中运动刚体 {int((owner >= 0).sum())}，静态 {int((owner < 0).sum())}")
    q = lambda t: np.percentile(t.detach().cpu().numpy(), [10, 50, 90]).round(3).tolist()
    print(f"  高度 z（10/50/90 分位）{q(z)} m；最长轴 {q(sc_max)} m；最短轴 {q(sc_min)} m；不透明度 {q(opac[top])}")
    print(f"  颜色均值 {cols[top].mean(0).detach().cpu().numpy().round(2).tolist()}；雷达佐证 {q(gs.support[top])}；"
          f"观测次数 {q(gs.obs_count[top])}；最陡观测俯角 {np.degrees(q(gs.obs_el[top])).round(1).tolist()}°")
    # ---- 反查训练视角 ----
    sel = torch.zeros(len(means), 1, device="cuda")
    sel[top] = 1.0
    rows = []
    for i, k in sc.train_views:
        m_, q_, s_, o_, _ = gs.world(i)
        with torch.no_grad():
            cov, _, _ = rasterization(m_, q_, s_, o_, sel, sc.viewmats[i, k][None], sc.K[None], sc.W, sc.H, packed=False)
        c = cov[0, ..., 0]
        m = c > 0.5
        if int(m.sum()) < 20:
            continue
        gt = sc.images[i, k].float()[m] / 255.0
        rows.append((i, k, int(m.sum()), float(gt.mean()), float((gt.max(-1).values - gt.min(-1).values).mean())))
    rows.sort(key=lambda r: -r[3])
    print(f"能看到这批高斯的训练视角 {len(rows)} 个。覆盖处真实像素最亮的 10 个（帧, 相机, 像素数, 亮度, 饱和度）：")
    for r in rows[:10]:
        print("   ", r)
    print("最暗的 5 个：")
    for r in rows[-5:]:
        print("   ", r)
    bright = [r for r in rows if r[3] > 0.6]
    print(f"覆盖处平均亮度 > 0.6 的视角：{len(bright)} / {len(rows)}；涉及帧 {sorted({r[0] for r in bright})[:30]}")
    # 这些帧在鬼影位置有没有运动轨迹框
    cxy = means[top, :2].mean(0).detach().cpu().numpy()
    near = []
    for f in sorted({r[0] for r in bright}):
        for t, x_, y_, yaw in boxes_at(sc.al["tracks"], f):
            if math.hypot(x_ - cxy[0], y_ - cxy[1]) < 4:
                near.append((f, t["id"], t["cls"], t["moving"]))
    print(f"鬼影中心 W0 {cxy.round(2).tolist()}；这些帧在 4 m 内的自动标注轨迹（帧, id, 类, 运动）：{near[:20]}")
    vis = torch.cat([img, mask[..., None].float().repeat(1, 1, 3)], 1).cpu().numpy()
    Image.fromarray((vis * 255).astype(np.uint8)).save(os.path.join(d, "teacher", f"ghost_{vi}.jpg"))
    if bright:
        i, k = bright[0][0], bright[0][1]
        Image.fromarray(sc.images[i, k].cpu().numpy()).save(os.path.join(d, "teacher", f"ghost_{vi}_src_f{i}_c{k}.jpg"))


if __name__ == "__main__":
    main()
