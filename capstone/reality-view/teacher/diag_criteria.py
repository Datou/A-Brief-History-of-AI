"""三个「外观正确性」判据的预注册验证（见 out/p0_runs/2026-11-27_mask_grad_p0.md §12.2）。

只吃现有 gaussians.pt + 训练相机位姿，零外部模型 / 零任意视角 GT。
逐高斯算三个量，再按 alpha 混合权重投到像素：

  M      屏幕空间放大率 = A_novel / max_{v in 训练视锥} A_v
         A = (s1 s2 s3) * sqrt(u^T Sigma^-1 u) / z^2   （角面积，f^2 在比值里约掉）
         恒等式 det(P Sigma P^T) = det(Sigma) * u^T Sigma^-1 u
  N_eff  有效高斯密度 = R / sum_r (out_r/alpha)^2
         每颗高斯给独立 Rademacher 符号 s_i，q_r = sum_i w_i s_i，E[q_r^2] = sum_i w_i^2
         => N_eff = 1 / sum_i w_i^2（Rényi-2 参与率，权重熵的无偏代理）
  dtheta 视角外推角 = arccos(dbar . u_novel)，dbar = normalize(sum_v A_v * u_v)

数值只在同名 .json 里；本脚本 stdout 不打印任何 ROI 数字，保证「视觉判断先于裸数字」。
四列热力图盲标 CRIT 1..4（顺序随机），映射写进 JSON。

用法:
  python diag_criteria.py <片段> --name _mg_base --frame 104 --out <jpg>
"""
import argparse
import json
import math
import os

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.stats import rankdata, spearmanr
from gsplat import rasterization

from fit import render_with_conf
from render import load_teacher
from scene import ego_to_w0, intrinsics
from ab_cars import W, H, c2e_of

DEV = "cuda"
ROIS = {"smear_wall": (0.58, 0.12, 0.99, 0.85),
        "control_left": (0.02, 0.15, 0.35, 0.80)}
BAD_VIEW = (0.0, 12.0, 14.0, 6.6, 25.0, 55.0)
GOOD_VIEW = (0.0, 10.0, 10.0, 0.0, 18.0, 60.0)
R_PROBES = 12
CHUNK = 4096
SEED = 20261128
NEAR, FAR = 0.2, 300.0


def roi_mask(shape, box):
    x0, y0, x1, y1 = box
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    return ((xx >= x0 * shape[1]) & (xx < x1 * shape[1])
            & (yy >= y0 * shape[0]) & (yy < y1 * shape[0]))


def quat_to_R(q):
    """(w,x,y,z) -> 局部到世界的旋转 [B,3,3]。"""
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], -1).reshape(-1, 3, 3)


def projected_area(means, R, s3, cam_pos, cam_fwd=None, cos_diag=0.0):
    """角面积 A [B,V]、单位视线 u [B,V,3]（高斯->相机）、距离 z [B,V]、视锥内 valid [B,V]。"""
    d = cam_pos[None, :, :] - means[:, None, :]
    z = d.norm(dim=-1).clamp_min(1e-6)
    u = d / z[..., None]
    t = torch.einsum("bji,bvj->bvi", R, u)                 # R^T u
    q = (t * t * (1.0 / (s3 * s3 + 1e-8))[:, None, :]).sum(-1)
    A = s3.prod(-1)[:, None] * q.sqrt() / (z * z)
    valid = (z > NEAR) & (z < FAR)
    if cam_fwd is not None:
        cosang = (-u * cam_fwd[None, :, :]).sum(-1)         # 相机 -> 高斯 与光轴夹角
        valid &= cosang > cos_diag
    return A, u, z, valid


@torch.no_grad()
def train_footprint(gs, sc, means, R, s3):
    """遍历全部训练相机（视锥圆锥判定，保守：宁可把 A_train_max 估大 -> M 估小）。"""
    cam_pos = torch.stack([sc.c2w[i, k, :3, 3] for i, k in sc.train_views]).to(DEV)
    cam_fwd = torch.stack([sc.c2w[i, k, :3, 2] for i, k in sc.train_views]).to(DEV)
    K = sc.K
    tanx, tany = (sc.W / 2) / float(K[0, 0]), (sc.H / 2) / float(K[1, 1])
    cos_diag = 1.0 / math.sqrt(1 + tanx * tanx + tany * tany)
    n = len(means)
    A_max = torch.zeros(n, device=DEV)
    dbar = torch.zeros(n, 3, device=DEV)
    for s in range(0, n, CHUNK):
        e = min(n, s + CHUNK)
        A, u, _, valid = projected_area(means[s:e], R[s:e], s3[s:e], cam_pos, cam_fwd, cos_diag)
        w = torch.where(valid, A, torch.zeros_like(A))
        A_max[s:e] = w.amax(1)
        dbar[s:e] = (w[..., None] * u).sum(1)
        del A, u, valid, w
        if s % (CHUNK * 40) == 0:
            print(f"  train footprint {s}/{n}", flush=True)
    dbar = dbar / dbar.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return A_max, dbar, len(cam_pos)


@torch.no_grad()
def view_maps(gs, frame, c2w, K, means, quats, scales, opac, cols, logM, dth_rad, R_all, A_novel):
    """一次带判据特征的渲染 + R 次 Rademacher 探针 + conf。"""
    V = torch.linalg.inv(c2w)
    feats = torch.cat([cols, logM[:, None], dth_rad[:, None]], -1)
    out, alpha, info = rasterization(means, quats, scales, opac, feats, V[None], K[None], W, H,
                                     render_mode="RGB", packed=False, near_plane=NEAR, far_plane=FAR)
    a = alpha[0, ..., 0]
    cov = a > 0.5
    logM_px = torch.where(cov, out[0, ..., 3] / a.clamp_min(1e-3), torch.zeros_like(a))
    dth_px = torch.where(cov, out[0, ..., 4] / a.clamp_min(1e-3), torch.zeros_like(a)) * 180 / math.pi

    gen = torch.Generator(device=DEV).manual_seed(SEED)
    n = len(means)
    s2 = torch.zeros(H, W, device=DEV)
    for _ in range(R_PROBES):
        sgn = (torch.randint(0, 2, (n, 1), device=DEV, generator=gen) * 2 - 1).float()
        o, al, _ = rasterization(means, quats, scales, opac, sgn, V[None], K[None], W, H,
                                 render_mode="RGB", packed=False, near_plane=NEAR, far_plane=FAR)
        q = o[0, ..., 0] / al[0, ..., 0].clamp_min(1e-3)
        s2 += torch.where(cov, q * q, torch.zeros_like(q))
    n_eff = torch.where(cov, R_PROBES / s2.clamp_min(1e-6), torch.zeros_like(s2))

    rgb, conf, _, _ = render_with_conf(gs, frame, c2w, K, W, H, gs.obs_count, gs.support, gs.obs_el)
    radii = info.get("radii", None)
    conics = info.get("conics", None)
    # V0：解析角面积 * f^2 与 gsplat 投影几何的一致性。
    # 原预注册口径用 radii 的 r_x*r_y；但 gsplat 的 radii 是 2D 协方差的**轴向** 3sigma
    # 半径，r_x*r_y = sqrt(cxx*cyy)，而解析 A 对应 sqrt(det Sigma_2d) = sqrt(cxx*cyy-cxy^2)。
    # 旋转的各向异性高斯上两者会系统性分歧，所以两个口径都报，不藏差异。
    rho_v0, rho_v0_det = None, None
    if radii is not None:
        rr = radii[0]
        vis = (rr[:, 0] > 0) & (rr[:, 1] > 0)
        if int(vis.sum()) > 1000:
            idx = torch.nonzero(vis)[:, 0]
            idx = idx[torch.randperm(len(idx), device=DEV)[:20000]]
            a_px = (float(K[0, 0] * K[1, 1]) * A_novel[idx]).cpu().numpy()
            rp = (rr[:, 0] * rr[:, 1])[idx].cpu().numpy()
            rho_v0 = float(spearmanr(a_px, rp).correlation)
            if conics is not None:
                c = conics[0][idx]
                det_inv = (c[:, 0] * c[:, 2] - c[:, 1] * c[:, 1]).clamp_min(1e-9)
                rho_v0_det = float(spearmanr(a_px, det_inv.rsqrt().cpu().numpy()).correlation)
    maps = {"rgb": rgb.clamp(0, 1).cpu().numpy(),
            "conf": conf.cpu().numpy(), "logM": logM_px.cpu().numpy(),
            "n_eff": n_eff.cpu().numpy(), "dtheta": dth_px.cpu().numpy(),
            "cov": cov.cpu().numpy()}
    return maps, {"radii_product": rho_v0, "sqrt_det_cov2d": rho_v0_det}


def auc(score, pos, neg, rng, cap=20000):
    p, n = score[pos], score[neg]
    if len(p) > cap:
        p = rng.choice(p, cap, replace=False)
    if len(n) > cap:
        n = rng.choice(n, cap, replace=False)
    if not len(p) or not len(n):
        return None
    r = rankdata(np.concatenate([p, n]))
    return round(float((r[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n))), 4)


def heat(score, lo, hi):
    """jet 近似：高分（坏）= 红，低分（好）= 蓝。"""
    t = np.clip((np.asarray(score, np.float32) - lo) / (hi - lo), 0, 1)
    r = np.clip(1.5 - np.abs(4 * t - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * t - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * t - 1), 0, 1)
    return Image.fromarray((np.stack([r, g, b], -1) * 255).astype(np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--name", default="_mg_base")
    ap.add_argument("--aware", type=int, default=0)
    ap.add_argument("--frame", type=int, default=104)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "out", "check", "criteria_blind.jpg")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    gs, sc = load_teacher(a.clip, name=a.name, class_aware=bool(a.aware))
    gs.geo_check, gs.conf_fix = True, False

    with torch.no_grad():
        means, quats, scales, opac, cols = gs.world(a.frame)
    R_all = quat_to_R(quats)
    static = (gs.params["owner"] < 0)
    print(f"gaussians {len(means)}  static {int(static.sum())}", flush=True)

    A_max, dbar, n_train = train_footprint(gs, sc, means, R_all, scales)

    views = []
    report = {"clip": os.path.basename(a.clip), "name": a.name, "frame": a.frame,
              "n_gaussians": len(means), "n_train_cameras": n_train,
              "r_probes": R_PROBES, "rois": ROIS, "views": []}
    rng = np.random.default_rng(SEED)
    order = rng.permutation(4)                    # 盲标：0=conf 1=M 2=N_eff 3=dtheta
    report["blind_mapping"] = {f"CRIT {i+1}": ["1-conf", "log10(M)", "-log10(N_eff)", "dtheta_deg"][int(order[i])]
                               for i in range(4)}

    for vi, v in enumerate((BAD_VIEW, GOOD_VIEW)):
        az, el, dist, lx, ly, fov = v
        c2e, _ = c2e_of(az, el, dist, lx, ly, fov)
        c2w = torch.from_numpy(ego_to_w0(sc.poses[a.frame]) @ c2e).float().to(DEV)
        K = torch.from_numpy(intrinsics(W, H, fov)).to(DEV)
        cam_n = c2w[:3, 3][None]
        with torch.no_grad():
            A_n, u_n, _, _ = projected_area(means, R_all, scales, cam_n)
        A_n, u_n = A_n[:, 0], u_n[:, 0]
        # 动态刚体逐帧位移，用单帧世界坐标跨训练帧算 A_max 无意义；给中性值，避免污染判据
        A_ok = torch.where(static, A_max, A_n)
        dbar_ok = torch.where(static[:, None], dbar, u_n)
        M = (A_n / A_ok.clamp_min(1e-12)).clamp(1e-3, 1e4)
        logM = M.log10().clamp(-1, 3)
        dth = torch.arccos((dbar_ok * u_n).sum(-1).clamp(-1, 1))
        maps, rho_v0 = view_maps(gs, a.frame, c2w, K, means, quats, scales, opac, cols,
                                 logM, dth, R_all, A_n)
        views.append((v, maps))
        print(f"  view {vi+1} rendered", flush=True)

        # ---- 数值（只进 JSON） ----
        pos = roi_mask((H, W), ROIS["smear_wall"]) & maps["cov"]
        neg = roi_mask((H, W), ROIS["control_left"]) & maps["cov"]
        med = lambda x, m: float(np.median(x[m])) if m.any() else None
        scores = {"1-conf": 1.0 - maps["conf"], "log10(M)": maps["logM"],
                  "-log10(N_eff)": -np.log10(np.maximum(maps["n_eff"], 0.1)),
                  "dtheta_deg": maps["dtheta"]}
        entry = {"view": list(v), "label": "bad_chase" if vi == 0 else "good_reference",
                 "spearman_analytic_vs_gsplat": rho_v0,
                 "roi": {}, "auc_vs_roi": {}, "spearman_vs_conf": {},
                 "frac_M_gt_10_covered": round(float((maps["logM"][maps["cov"]] > 1).mean()), 4),
                 "frac_M_gt_1_covered": round(float((maps["logM"][maps["cov"]] > 0).mean()), 4),
                 "frac_M_gt_3_covered": round(float((maps["logM"][maps["cov"]] > math.log10(3)).mean()), 4)}
        for name, box in ROIS.items():
            m = roi_mask((H, W), box) & maps["cov"]
            entry["roi"][name] = {
                "pixels": int(m.sum()),
                "median_M": round(10 ** med(maps["logM"], m), 3) if m.any() else None,
                "median_N_eff": round(med(maps["n_eff"], m), 2) if m.any() else None,
                "median_dtheta_deg": round(med(maps["dtheta"], m), 2) if m.any() else None,
                "mean_conf": round(float(maps["conf"][m].mean()), 3) if m.any() else None}
        for k, s in scores.items():
            entry["auc_vs_roi"][k] = auc(s, pos, neg, rng)
        allpix = maps["cov"]
        sub = rng.choice(int(allpix.sum()), min(20000, int(allpix.sum())), replace=False)
        flat = lambda x: x[allpix][sub]
        for k, s in scores.items():
            entry["spearman_vs_conf"][k] = round(float(spearmanr(flat(s), flat(maps["conf"])).correlation), 4)
        report["views"].append(entry)

    # ---- 盲标热力图（视觉判断先于数字） ----
    names = ["1-conf", "log10(M)", "-log10(N_eff)", "dtheta_deg"]
    ranges = [(0.0, 1.0), (-1.0, 3.0), (-2.0, 1.0), (0.0, 120.0)]
    head = 30
    canvas = Image.new("RGB", (W * 5, (H + head) * len(views)), (18, 18, 18))
    d = ImageDraw.Draw(canvas)
    for vi, (v, m) in enumerate(views):
        y = vi * (H + head)
        d.text((6, y + 7), f"VIEW {vi+1}: az={v[0]:g} el={v[1]:g} d={v[2]:g}", fill=(215, 215, 215))
        for j in range(4):
            d.text((W * (j + 1) + 8, y + 7), f"CRIT {j+1}", fill=(215, 215, 215))
        im = Image.fromarray((m["rgb"] * 255).astype(np.uint8))
        dr = ImageDraw.Draw(im)
        for rname, box in ROIS.items():
            col = (255, 60, 60) if rname == "smear_wall" else (60, 255, 60)
            dr.rectangle([box[0] * W, box[1] * H, box[2] * W, box[3] * H], outline=col, width=2)
        canvas.paste(im, (0, y + head))
        for j, oi in enumerate(order):
            k, (lo, hi) = int(oi), ranges[int(oi)]
            s = {"1-conf": 1.0 - m["conf"], "log10(M)": m["logM"],
                 "-log10(N_eff)": -np.log10(np.maximum(m["n_eff"], 0.1)),
                 "dtheta_deg": m["dtheta"]}[names[k]]
            s = np.where(m["cov"], s, lo)
            canvas.paste(heat(s, lo, hi), (W * (j + 1), y + head))
    canvas.save(out, quality=92)
    report["image"] = out
    with open(out.replace(".jpg", ".json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()
