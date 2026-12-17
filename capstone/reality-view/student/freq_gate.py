"""P0-A：orbit 样本的频域监督门（见 out/p0_runs/2026-11-27_mask_grad_p0.md §14）。

高俯角 GS 伪真值 = 可信的低频几何布局 + 不可信的高频外观。
本模块只改「哪一部分速度场误差进 loss」，不改 target、不改视角域、不改模型。

    e   = (v - (eps - x0)) * sqrt(w)          # 空间权重放进时域信号
    E   = fft2(e, norm="ortho")               # 酉变换
    loss = sum(|E|^2 * W_f) / (sum(w) * C)    # Parseval

W_f(r) = alpha + (1-alpha) * exp(-(r/r0)^2)，r 是 latent 上的归一化频率半径。
alpha=1 ⇒ W_f≡1 ⇒ sum(|E|^2)=sum(e^2)，前向 loss 与梯度都与原式逐位等价
（A0 断言，由 check_freq_gate.py 验证）。

仅 kind==0（orbit）样本降高频；holdout/nearby 的 W_f 恒为 1，
真实相机帧必须保留全频逐像素监督。
"""
import torch


def freq_weight(shape, alpha=1.0, r0=0.12, device="cuda", orbit_only=True, kind=None):
    """[N,1,H,W] 频率权重图。alpha=1 时恒为 1，此时调用方可直接走原 loss。"""
    h, wid = shape[-2], shape[-1]
    fy = torch.fft.fftfreq(h, device=device)
    fx = torch.fft.fftfreq(wid, device=device)
    r = (fy[:, None] ** 2 + fx[None, :] ** 2).sqrt()
    W = alpha + (1.0 - alpha) * torch.exp(-((r / r0) ** 2))
    W = W[None, None]                                        # [1,1,H,W]
    if not orbit_only or kind is None:
        return W
    n = len(kind)
    m = (kind == 0).view(n, 1, 1, 1)
    ones = torch.ones((n, 1, h, wid), device=device, dtype=W.dtype)
    return torch.where(m, W.expand(n, 1, h, wid), ones)     # type 0 = orbit


def band_loss(e, W_f):
    """sum(|FFT(e)|^2 * W_f)；e 与 W_f 同 device，e 形状 [N,C,H,W]。"""
    E = torch.fft.fft2(e, norm="ortho")
    p = E.real.square() + E.imag.square()
    return (p * W_f).sum()


def split_band_energy(e, r0=0.12):
    """诊断用：返回 (低频能量, 高频能量)，按 r<=r0 硬切，口径与 W_f 不同但可解释。"""
    h, w = e.shape[-2], e.shape[-1]
    fy = torch.fft.fftfreq(h, device=e.device)
    fx = torch.fft.fftfreq(w, device=e.device)
    r = (fy[:, None] ** 2 + fx[None, :] ** 2).sqrt()
    low = (r <= r0)[None, None]
    E = torch.fft.fft2(e, norm="ortho")
    p = E.real.square() + E.imag.square()
    return float((p * low).sum()), float((p * ~low).sum())
