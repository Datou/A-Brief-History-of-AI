"""学生模型 = 场景编码器（对应 Tesla 的 UVE）+ 视角条件扩散 DiT（对应 Reality View 分支）。

SceneEncoder：6 路相机 ResNet-18 特征 token（+ 每 token 射线的 Plücker 嵌入 + 相机 id）
              + 雷达距离图像 patch token（+ patch 内点平均位置的傅里叶编码）
              -> Perceiver 重采样成 512 个场景 token。不建 BEV、不做投影，几何关系全靠注意力学。
ViewDiT：     SD-VAE 潜变量 4x28x48，patch 2 -> 336 token；每个 token 加目标相机射线的 Plücker 嵌入
              （拖动视角的唯一入口）；每层 adaLN-Zero(t) 自注意力 + 交叉注意力到场景 token + MLP。
训练目标：     rectified flow，x_t = (1-t) x0 + t eps，预测 v = eps - x0。
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


def fourier(x, nf, max_freq):
    """x: [..., d] -> [..., d * 2 * nf]"""
    freqs = (2.0 ** torch.linspace(0, math.log2(max_freq), nf, device=x.device)) * math.pi
    a = x[..., None] * freqs
    return torch.cat([a.sin(), a.cos()], -1).flatten(-2)


def plucker(origin, dirs, scale=0.05):
    """origin [..., 3], dirs [..., 3]（单位向量）-> [..., 6]。矩项乘 scale 压到与方向同量级。"""
    return torch.cat([dirs, torch.cross(origin.expand_as(dirs), dirs, dim=-1) * scale], -1)


def camera_rays(c2e, K, H, W, gh, gw):
    """c2e [B,4,4] 或 [B,3,4]，K [B,3,3] -> 网格中心射线的 Plücker [B, gh*gw, 6]。"""
    dev = c2e.device
    v, u = torch.meshgrid((torch.arange(gh, device=dev) + 0.5) * (H / gh), (torch.arange(gw, device=dev) + 0.5) * (W / gw), indexing="ij")
    uv = torch.stack([u, v], -1).reshape(1, -1, 2)
    xy = (uv - K[:, None, :2, 2]) / torch.stack([K[:, 0, 0], K[:, 1, 1]], -1)[:, None]      # [B, gh*gw, 2]
    d = torch.cat([xy, torch.ones_like(xy[..., :1])], -1)
    R, t = c2e[:, :3, :3], c2e[:, :3, 3]
    d = d @ R.transpose(1, 2)
    d = d / d.norm(dim=-1, keepdim=True)
    return plucker(t[:, None], d)


class Block(nn.Module):
    """通用 transformer 块：可选交叉注意力；adaLN 调制（cond=None 时退化成普通 pre-LN）。"""

    def __init__(self, d, heads, ctx_dim=None, cond_dim=None, mlp=4):
        super().__init__()
        self.n1 = nn.LayerNorm(d, elementwise_affine=cond_dim is None)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.cross = None
        if ctx_dim is not None:
            self.nc = nn.LayerNorm(d)
            self.cross = nn.MultiheadAttention(d, heads, kdim=ctx_dim, vdim=ctx_dim, batch_first=True)
        self.n2 = nn.LayerNorm(d, elementwise_affine=cond_dim is None)
        self.mlp = nn.Sequential(nn.Linear(d, d * mlp), nn.GELU(approximate="tanh"), nn.Linear(d * mlp, d))
        self.ada = None
        if cond_dim is not None:
            self.ada = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 6 * d))
            nn.init.zeros_(self.ada[1].weight); nn.init.zeros_(self.ada[1].bias)

    def forward(self, x, ctx=None, cond=None, self_attn=True):
        if self.ada is not None:
            s1, b1, g1, s2, b2, g2 = self.ada(cond)[:, None].chunk(6, -1)
        else:
            s1 = b1 = s2 = b2 = 0.0
            g1 = g2 = 1.0
        if self_attn:
            h = self.n1(x) * (1 + s1) + b1
            x = x + g1 * self.attn(h, h, h, need_weights=False)[0]
        if self.cross is not None and ctx is not None:
            h = self.nc(x)
            x = x + self.cross(h, ctx, ctx, need_weights=False)[0]
        h = self.n2(x) * (1 + s2) + b2
        return x + g2 * self.mlp(h)


class SceneEncoder(nn.Module):
    def __init__(self, ncam=6, d=512, n_latent=512, depth=4, heads=8, cam_hw=(192, 320)):
        super().__init__()
        r = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        self.cnn = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3)   # stride 16, 256 ch
        self.cam_proj = nn.Linear(256, d)
        self.ray_proj = nn.Linear(6 * 2 * 6, d)
        self.cam_id = nn.Embedding(ncam, d)
        self.cam_missing = nn.Parameter(torch.zeros(d))          # 被丢弃的相机用它占位
        self.gh, self.gw = cam_hw[0] // 16, cam_hw[1] // 16
        # 雷达：距离图像 [5,128,1024]（归一化距离、有效位、xyz/30）-> 16x32 patch token
        self.lidar_stem = nn.Sequential(
            nn.Conv2d(5, 64, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(64, 128, 3, stride=(2, 4), padding=1), nn.GELU(),
            nn.Conv2d(128, 256, 3, stride=(2, 4), padding=1), nn.GELU(),
            nn.Conv2d(256, d, 1))
        self.lidar_pos = nn.Linear(3 * 2 * 6, d)
        self.lidar_missing = nn.Parameter(torch.zeros(d))
        self.latents = nn.Parameter(torch.randn(n_latent, d) * 0.02)
        self.blocks = nn.ModuleList([Block(d, heads, ctx_dim=d) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(d)
        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, cams, cam_rays, cam_keep, lidar, lidar_keep):
        """cams [B,6,3,H,W] in [0,1]；cam_rays [6, gh*gw, 6]（固定标定）；cam_keep [B,6] bool；
        lidar [B,5,128,1024]；lidar_keep [B] bool。"""
        B, C = cams.shape[:2]
        x = (cams.flatten(0, 1) - self.img_mean) / self.img_std
        f = self.cnn(x)                                           # [B*6,256,gh,gw]
        f = self.cam_proj(f.flatten(2).transpose(1, 2))           # [B*6, T, d]
        f = f.view(B, C, -1, f.shape[-1])
        f = f + self.ray_proj(fourier(cam_rays, 6, 8))[None] + self.cam_id.weight[None, :, None]
        f = torch.where(cam_keep[:, :, None, None], f, self.cam_missing + self.cam_id.weight[None, :, None])
        ctx_cam = f.flatten(1, 2)
        l = self.lidar_stem(lidar)                                # [B,d,16,32]
        xyz = F.adaptive_avg_pool2d(lidar[:, 2:5] * lidar[:, 1:2], l.shape[-2:]) / F.adaptive_avg_pool2d(lidar[:, 1:2], l.shape[-2:]).clamp_min(1e-3)
        l = l.flatten(2).transpose(1, 2) + self.lidar_pos(fourier(xyz.flatten(2).transpose(1, 2), 6, 16))
        l = torch.where(lidar_keep[:, None, None], l, self.lidar_missing.expand_as(l))
        ctx = torch.cat([ctx_cam, l], 1)
        z = self.latents[None].expand(B, -1, -1)
        for blk in self.blocks:
            z = blk(z, ctx=ctx)
        return self.out_norm(z)


class ViewDiT(nn.Module):
    def __init__(self, in_ch=4, lat_hw=(28, 48), patch=2, d=768, depth=12, heads=12, ctx_dim=512):
        super().__init__()
        self.p, self.lh, self.lw, self.c = patch, lat_hw[0], lat_hw[1], in_ch
        self.gh, self.gw = lat_hw[0] // patch, lat_hw[1] // patch
        self.x_proj = nn.Linear(in_ch * patch * patch, d)
        self.pos = nn.Parameter(torch.randn(self.gh * self.gw, d) * 0.02)
        self.ray_proj = nn.Linear(6 * 2 * 6, d)
        self.t_mlp = nn.Sequential(nn.Linear(256, d), nn.SiLU(), nn.Linear(d, d))
        self.null_ctx = nn.Parameter(torch.zeros(1, 1, ctx_dim))     # CFG 无条件分支
        self.blocks = nn.ModuleList([Block(d, heads, ctx_dim=ctx_dim, cond_dim=d) for _ in range(depth)])
        self.final_norm = nn.LayerNorm(d, elementwise_affine=False)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(d, 2 * d))
        self.out = nn.Linear(d, in_ch * patch * patch)
        nn.init.zeros_(self.final_ada[1].weight); nn.init.zeros_(self.final_ada[1].bias)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def patchify(self, x):
        B = x.shape[0]
        x = x.view(B, self.c, self.gh, self.p, self.gw, self.p).permute(0, 2, 4, 1, 3, 5)
        return x.reshape(B, self.gh * self.gw, -1)

    def unpatchify(self, x):
        B = x.shape[0]
        x = x.view(B, self.gh, self.gw, self.c, self.p, self.p).permute(0, 3, 1, 4, 2, 5)
        return x.reshape(B, self.c, self.lh, self.lw)

    def forward(self, x, t, rays, ctx):
        """x [N,4,28,48]，t [N]，rays [N, gh*gw, 6]（目标相机 Plücker），ctx [N, S, ctx_dim]。"""
        h = self.x_proj(self.patchify(x)) + self.pos + self.ray_proj(fourier(rays, 6, 8))
        temb = self.t_mlp(fourier(t[:, None] * 1000, 128, 1000).view(len(t), -1)[:, :256])
        for blk in self.blocks:
            h = blk(h, ctx=ctx, cond=temb)
        s, b = self.final_ada(temb)[:, None].chunk(2, -1)
        h = self.final_norm(h) * (1 + s) + b
        return self.unpatchify(self.out(h))


class RealityView(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = SceneEncoder()
        self.dit = ViewDiT()

    def velocity(self, x, t, rays, ctx, scene_index):
        """scene_index [N]：每个目标对应批内哪个场景（一个场景编码一次、解码多个视角）。"""
        return self.dit(x, t, rays, ctx[scene_index])
