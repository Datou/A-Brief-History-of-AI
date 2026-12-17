"""P0-A A0/A1 自检：频率门代码正确性 + 独立性（跑训练前必须先过）。

用法: python check_freq_gate.py
"""
import json
import os

import torch

from freq_gate import band_loss, freq_weight

DEV = "cuda"
N, C, H, W = 8, 4, 28, 48
KIND = torch.tensor([0, 0, 1, 2, 0, 1, 2, 0], device=DEV)   # 0=orbit 1=holdout 2=nearby
R0, ALPHA = 0.12, 0.10


def run():
    torch.manual_seed(0)
    v = torch.randn(N, C, H, W, device=DEV, requires_grad=True)
    tgt = torch.randn(N, C, H, W, device=DEV)
    w = torch.rand(N, 1, H, W, device=DEV)
    denom = (w.sum() * C).clamp_min(1.0)

    def baseline(x):
        return (((x - tgt) ** 2) * w).sum() / denom

    def gated(x, alpha):
        e = (x - tgt) * w.sqrt()
        Wf = freq_weight((N, C, H, W), alpha, R0, DEV, orbit_only=True, kind=KIND)
        return band_loss(e, Wf) / denom

    # A0：alpha=1 时前向与梯度都应与原实现逐位等价
    l0 = baseline(v)
    g0 = torch.autograd.grad(l0, v, retain_graph=True)[0]
    l1 = gated(v, 1.0)
    g1 = torch.autograd.grad(l1, v)[0]
    rel_loss = float(((l0 - l1).abs() / l0.abs()).detach())
    rel_grad = float(((g0 - g1).norm() / g0.norm()).detach())

    # A1：alpha=0.10 时只有 orbit 的高频被压，真实帧样本权重恒为 1
    Wf = freq_weight((N, C, H, W), ALPHA, R0, DEV, orbit_only=True, kind=KIND)
    e = (v.detach() - tgt) * w.sqrt()
    E = torch.fft.fft2(e, norm="ortho")
    p = E.real.square() + E.imag.square()
    fy = torch.fft.fftfreq(H, device=DEV)
    fx = torch.fft.fftfreq(W, device=DEV)
    r = (fy[:, None] ** 2 + fx[None, :] ** 2).sqrt()
    high = (r > R0)[None, None]
    orb = (KIND == 0).view(N, 1, 1, 1)
    base_hi = float((p * high * orb).sum())
    gate_hi = float((p * Wf * high * orb).sum())
    hi_ratio = base_hi / max(gate_hi, 1e-12)
    real_w_min = float(Wf[KIND != 0].min())
    real_w_max = float(Wf[KIND != 0].max())
    orb_w_min = float(Wf[KIND == 0].min())

    rep = {
        "A0": {"rel_loss_diff": rel_loss, "rel_grad_diff": rel_grad,
               "pass": bool(rel_loss < 1e-4 and rel_grad < 1e-4)},
        "A1": {"orbit_high_band_suppression_x": round(hi_ratio, 3),
               "real_frame_w_min": real_w_min, "real_frame_w_max": real_w_max,
               "orbit_w_min": round(orb_w_min, 4),
               "pass": bool(hi_ratio >= 3.0 and abs(real_w_min - 1.0) < 1e-6
                            and abs(real_w_max - 1.0) < 1e-6)},
        "config": {"alpha": ALPHA, "r0": R0, "shape": [N, C, H, W],
                   "orbit_only": True},
    }
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "out", "check", "freq_gate_check.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    print(json.dumps(rep, ensure_ascii=False, indent=1), flush=True)
    print("saved", out, flush=True)
    return rep


if __name__ == "__main__":
    r = run()
    raise SystemExit(0 if r["A0"]["pass"] and r["A1"]["pass"] else 1)
