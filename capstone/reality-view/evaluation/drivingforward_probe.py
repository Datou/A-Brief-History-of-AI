"""Read-only DrivingForward-SF probe on our own six-camera clip.

Runs the official DrivingForward-SF weights (depth_net + gs_net) with the
inference path described in the official repository / mini-reality-view:
six cameras -> per-pixel depth -> 3D Gaussians -> rasterized novel view.

This is a compatibility adapter, not a new trained model. Our ego frame is
(x right, y forward, z up); DrivingForward's voxel space follows DDAD/nuScenes
(x forward, y left, z up), so extrinsics are rotated into that frame before
inference. Output is rendered in our usual ego frame.
"""
import argparse
import json
import math
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT / "drivingforward"
LOGS = Path("E:/reality-data/rgb-reviewed-20261207")
WEIGHTS = Path("C:/Users/doggi/.codex/data/drivingforward-official-20261217/weights_SF")
OUT = HERE.parents[2] / "out/check/reality-drivingforward-20261217"
SOURCE_WH = (640, 352)  # network/render size used by DrivingForward config (width, height)

# DrivingForward official camera order: FRONT, FRONT_LEFT, FRONT_RIGHT,
# BACK_LEFT, BACK_RIGHT, BACK. In our ego frame (x right, y forward, z up)
# the c2e optical axis shows: yaw +60 -> right/front, +120 -> right/back,
# -120 -> left/back, -60 -> left/front.
OFFICIAL_NAMES = ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
                  "CAM_BACK_LEFT", "CAM_BACK_RIGHT", "CAM_BACK"]
OUR_CAM_FOR_OFFICIAL = [0, 5, 1, 4, 2, 3]

# ours (right, forward, up) -> nuScenes/DDAD (forward, left, up)
R_OURS_TO_NUSC = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]], np.float32)


def to_nusc_transform(t):
    out = np.eye(4, dtype=np.float32)
    out[:3, :3] = R_OURS_TO_NUSC @ t[:3, :3]
    out[:3, 3] = R_OURS_TO_NUSC @ t[:3, 3]
    return out


def _stub_pytorch3d():
    """axis_angle_to_matrix is imported by VFNet but unused in SF inference."""
    if "pytorch3d.transforms" in sys.modules:
        return
    try:
        import pytorch3d.transforms  # noqa: F401
        return
    except ImportError:
        pass
    package = types.ModuleType("pytorch3d")
    package.__path__ = []
    transforms = types.ModuleType("pytorch3d.transforms")

    def axis_angle_to_matrix(axis_angle):
        theta = axis_angle.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        k = axis_angle / theta
        zero = torch.zeros_like(k[..., :1])
        kx, ky, kz = k[..., 0:1], k[..., 1:2], k[..., 2:3]
        K = torch.cat([zero, -kz, ky, kz, zero, -kx, -ky, kx, zero], -1).reshape(*k.shape[:-1], 3, 3)
        eye = torch.eye(3, dtype=axis_angle.dtype, device=axis_angle.device)
        return eye + torch.sin(theta)[..., None] * K + (1 - torch.cos(theta))[..., None] * (K @ K)

    transforms.axis_angle_to_matrix = axis_angle_to_matrix
    package.transforms = transforms
    sys.modules["pytorch3d"] = package
    sys.modules["pytorch3d.transforms"] = transforms


def _import_official():
    _stub_pytorch3d()
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    # Do not execute models/__init__.py: it imports the training/dataset stack
    # (dgp/packnet/nuscenes-devkit) which SF inference never needs.
    if "models" not in sys.modules:
        pkg = types.ModuleType("models")
        pkg.__path__ = [str(REPO / "models")]
        sys.modules["models"] = pkg
    from network.depth_network import DepthNetwork
    from models.gaussian.gaussian_network import GaussianNetwork
    from models.gaussian.gaussian_renderer import render as rasterize
    from models.gaussian.utils import (depth2pc, focal2fov, getProjectionMatrix,
                                       rotate_sh)
    from einops import rearrange
    return dict(DepthNetwork=DepthNetwork, GaussianNetwork=GaussianNetwork,
                rasterize=rasterize, depth2pc=depth2pc, focal2fov=focal2fov,
                getProjectionMatrix=getProjectionMatrix, rotate_sh=rotate_sh,
                rearrange=rearrange)


def load_cfg():
    with open(REPO / "configs/nuscenes/main.yaml") as f:
        cfg = yaml.safe_load(f)
    cfg["model"]["mode"] = "eval"
    cfg["model"]["novel_view_mode"] = "SF"
    cfg["model"]["weights_init"] = False
    cfg["model"]["num_layers"] = 18
    cfg["data"]["num_cams"] = 6
    cfg["training"]["batch_size"] = 1
    cfg["training"]["frame_ids"] = [0]
    cfg["training"]["depth_flip"] = False
    return cfg


def _rotate_sh_compat(sh_coefficients, rotations):
    """e3nn 0.6 keeps Wigner-D constants on CPU; compute the small angle->D part on CPU."""
    from e3nn.o3 import matrix_to_angles, wigner_D
    from einops import einsum
    from math import isqrt
    device, dtype = sh_coefficients.device, sh_coefficients.dtype
    alpha, beta, gamma = matrix_to_angles(rotations.detach().cpu().float())
    result = []
    for degree in range(isqrt(sh_coefficients.shape[-1])):
        D = wigner_D(degree, alpha, beta, gamma).to(device=device, dtype=dtype)
        result.append(einsum(D, sh_coefficients[..., degree ** 2:(degree + 1) ** 2],
                             "... i j, ... j -> ... i"))
    return torch.cat(result, dim=-1)


class DrivingForwardSF:
    def __init__(self, device="cuda"):
        mods = _import_official()
        mods["rotate_sh"] = _rotate_sh_compat
        self.mods = mods
        self.device = torch.device(device)
        self.cfg = load_cfg()
        depth = mods["DepthNetwork"](self.cfg)
        gs = mods["GaussianNetwork"](rgb_dim=3, depth_dim=1)
        for name, net in (("depth_net", depth), ("gs_net", gs)):
            state = torch.load(WEIGHTS / f"{name}.pth", map_location="cpu", weights_only=True)
            net.load_state_dict({k: state[k] for k in net.state_dict()})
            net.eval().to(self.device)
            for p in net.parameters():
                p.requires_grad_(False)
        self.depth_net, self.gs_net = depth, gs
        self.max_depth = float(self.cfg["training"]["max_depth"])
        self.min_depth = float(self.cfg["training"]["min_depth"])
        self.focal_length_scale = float(self.cfg["training"]["focal_length_scale"])
        self.fusion_level = int(self.cfg["model"]["fusion_level"])
        self.width, self.height = SOURCE_WH
        self.report = {}

    @torch.inference_mode()
    def load_inputs(self, clip_dir, frame):
        index = json.loads((Path(clip_dir) / "index.json").read_text())
        rec = index["frames"][frame]
        calib = index["calib"]
        images, scaled = [], []
        w0, h0 = calib[0]["w"], calib[0]["h"]
        W, H = SOURCE_WH
        for out_slot, our_cam in enumerate(OUR_CAM_FOR_OFFICIAL):
            cal = calib[our_cam]
            image_path = Path(clip_dir) / rec["imgs"][our_cam]
            with Image.open(image_path) as im:
                im = im.convert("RGB")
                assert im.size == (w0, h0), (im.size, w0, h0)
                images.append(np.asarray(im.resize((W, H), Image.Resampling.LANCZOS)))
            focal = h0 / 2.0 / math.tan(math.radians(cal["fovY"]) / 2.0)
            k = np.array([[focal, 0., w0 / 2.0], [0., focal, h0 / 2.0], [0., 0., 1.]], np.float32)
            k[0] *= W / float(w0)
            k[1] *= H / float(h0)
            scaled.append(k)
        rgb = torch.from_numpy(np.stack(images))[None].permute(0, 1, 4, 2, 3).contiguous().float() / 255
        rgb = rgb.to(self.device)
        c2e = []
        for our_cam in OUR_CAM_FOR_OFFICIAL:
            t = np.eye(4, dtype=np.float32)
            t[:3, :] = np.asarray(calib[our_cam]["c2e"], np.float32)
            c2e.append(to_nusc_transform(t))
        extr = torch.from_numpy(np.stack(c2e)).float()[None].to(self.device)
        inv = torch.linalg.inv(extr)
        # All official nuScenes masks are 1 except a small rear-camera mask.
        # Our simulated frames have no ego hood; use ones unless --nusc-mask.
        mask = torch.ones((1, 6, 1, H, W), dtype=torch.float32, device=self.device)
        inputs = {("color", 0, 0): rgb, ("color_aug", 0, 0): rgb, "mask": mask,
                  "extrinsics": extr, "extrinsics_inv": inv}
        for scale in range(self.fusion_level + 2):
            k = np.stack(scaled).copy()
            k[:, :2] /= 2 ** scale
            inputs[("K", scale)] = torch.from_numpy(k).float()[None].to(self.device)
            inputs[("inv_K", scale)] = torch.from_numpy(np.linalg.inv(k)).float()[None].to(self.device)
        self._k0 = np.stack(scaled)
        self._c2e_nusc = np.stack(c2e)
        return inputs

    def to_depth(self, disp, K):
        min_disp = 1.0 / self.max_depth
        max_disp = 1.0 / self.min_depth
        disp_range = max_disp - min_disp
        disp = F.interpolate(disp, [self.height, self.width], mode="bilinear", align_corners=False)
        disp = min_disp + disp_range * disp
        depth = 1.0 / disp
        return depth * K[:, 0:1, 0:1].unsqueeze(2) / self.focal_length_scale

    @torch.inference_mode()
    def predict(self, inputs):
        """Return xyz [N,3] in canonical nuScenes ego frame + Gaussian fields."""
        mods = self.mods
        t0 = time.perf_counter()
        depth_feats = self.depth_net(inputs)
        outputs = {}
        for cam in range(6):
            g = depth_feats[("cam", cam)]
            disp = g[("disp", 0)]
            depth = self.to_depth(disp, inputs[("K", 0)][:, cam, ...])
            g[("depth", 0, 0)] = depth
            g[("e2c_extr", 0, 0)] = inputs["extrinsics_inv"][:, cam, ...]
            g[("c2e_extr", 0, 0)] = inputs["extrinsics"][:, cam, ...]
            g[("xyz", 0, 0)] = mods["depth2pc"](depth, g[("e2c_extr", 0, 0)], inputs[("K", 0)][:, cam, ...])
            g[("pts_valid", 0, 0)] = (depth[:, 0] != 0).reshape(depth.shape[0], -1)
            g["img_feat"] = g[("img_feat", 0, 0)]
            rot, scale, opacity, sh = self.gs_net(
                inputs[("color", 0, 0)][:, cam, ...], depth, g["img_feat"])
            c2w_rot = mods["rearrange"](g[("c2e_extr", 0, 0)][..., :3, :3],
                                         "k i j -> k () () () i j")
            sh = mods["rotate_sh"](sh, c2w_rot[..., None, :, :])
            g[("rot_maps", 0, 0)] = rot
            g[("scale_maps", 0, 0)] = scale
            g[("opacity_maps", 0, 0)] = opacity
            g[("sh_maps", 0, 0)] = sh
            outputs[("cam", cam)] = g
        torch.cuda.synchronize() if self.device.type == "cuda" else None
        t_infer = time.perf_counter() - t0
        xyz_all, rot_all, scale_all, opacity_all, sh_all, depth_all = [], [], [], [], [], []
        for cam in range(6):
            g = outputs[("cam", cam)]
            dmap = g[("depth", 0, 0)][0, 0]  # [H,W]
            pad = F.pad(dmap[None, None], (1, 1, 1, 1), mode="replicate")
            spread = F.max_pool2d(pad, 3, stride=1) + F.max_pool2d(-pad, 3, stride=1)
            flying = ((spread / dmap.clamp_min(1e-3)) > 0.25).reshape(-1)
            valid = g[("pts_valid", 0, 0)][0] & ~flying
            xyz = g[("xyz", 0, 0)][0]
            rot = g[("rot_maps", 0, 0)][0].permute(1, 2, 0).reshape(-1, 4)
            scale = g[("scale_maps", 0, 0)][0].permute(1, 2, 0).reshape(-1, 3)
            opacity = g[("opacity_maps", 0, 0)][0].permute(1, 2, 0).reshape(-1, 1)
            sh = mods["rearrange"](g[("sh_maps", 0, 0)][0], "p s r rgb sh -> (p s r) sh rgb")
            xyz_all.append(xyz[valid]); rot_all.append(rot[valid]); scale_all.append(scale[valid])
            opacity_all.append(opacity[valid]); sh_all.append(sh[valid])
            depth_all.append(g[("depth", 0, 0)][0, 0].cpu())
        fields = (torch.cat(xyz_all), torch.cat(rot_all), torch.cat(scale_all),
                  torch.cat(opacity_all), torch.cat(sh_all))
        self.report["inference_s"] = t_infer
        self.report["gaussians"] = int(len(fields[0]))
        self.report["depth_stats_per_cam"] = [
            dict(min=float(d.min()), max=float(d.max()), mean=float(d.mean()),
                 median=float(d.median())) for d in depth_all]
        return fields

    def clean_fields(self, fields, target_c2e_nusc=None):
        """mini-reality-view --clean culls: faint opacity, ego box, lens sphere,
        tail corridor and 3x3 flying-pixel filter (the last is already in predict)."""
        xyz, rot, scale, opacity, sh = fields
        x, y, z = xyz.unbind(-1)
        ego = (x > -2.6) & (x < 3.9) & (y.abs() < 1.2) & (z < 2.0)
        faint = opacity.reshape(-1) < 0.05
        if target_c2e_nusc is not None:
            eye = torch.as_tensor(np.asarray(target_c2e_nusc)[:3, 3], dtype=xyz.dtype, device=xyz.device)
            lens = (xyz - eye).norm(dim=-1) < 1.8
            c0 = float(eye[0])
            # corridor forward of the rear bumper, between lens and car (canonical x fwd, y left)
            tail = (x > c0) & (x < -2.6) & (y.abs() < 2.0) & (z > 0.25)
        else:
            lens = torch.zeros_like(ego); tail = torch.zeros_like(ego)
        keep = ~(ego | faint | lens | tail)
        self.report["clean_stats"] = dict(kept=int(keep.sum()), ego=int(ego.sum()),
                                          faint=int(faint.sum()), lens=int(lens.sum()),
                                          tail=int(tail.sum()))
        return tuple(f[keep] for f in fields)

    def _target_from_c2e(self, c2e_nusc, K, width, height):
        mods = self.mods
        c2e = torch.as_tensor(c2e_nusc, device=self.device, dtype=torch.float32)
        e2c = torch.linalg.inv(c2e)
        view = e2c.T.contiguous()
        P = mods["getProjectionMatrix"](0.01, self.max_depth, torch.as_tensor(K, device=self.device, dtype=torch.float32), height, width).T
        P = P.to(device=self.device)
        return (mods["focal2fov"](float(K[0, 0]), width), mods["focal2fov"](float(K[1, 1]), height),
                view, view @ P, c2e[:3, 3])

    @torch.inference_mode()
    def render_camera(self, fields, c2e_nusc, K, width, height, bg=(1., 1., 1.)):
        fx, fy, view, proj, center = self._target_from_c2e(c2e_nusc, K, width, height)
        rgb = self.mods["rasterize"](fx, fy, height, width, view, proj, center,
                                     fields[0], None, fields[1], fields[2], fields[3], fields[4], list(bg))
        return rgb

    @torch.inference_mode()
    def render_source(self, fields, official_slot, width=None, height=None):
        width = width or SOURCE_WH[0]; height = height or SOURCE_WH[1]
        K = self._k0[official_slot].copy()
        if (width, height) != SOURCE_WH:
            K[0] *= width / SOURCE_WH[0]; K[1] *= height / SOURCE_WH[1]
        return self.render_camera(fields, self._c2e_nusc[official_slot], K, width, height, bg=(1., 1., 1.))

    def render_chase(self, fields, camera_spec, width=640, height=360, bg=(1., 1., 1.)):
        """camera_spec is our usual ego-frame c2e + K (from a view definition)."""
        c2e = to_nusc_transform(camera_spec["c2e"])
        return self.render_camera(fields, c2e, camera_spec["K"], width, height, bg=bg)


def save_tensor(path, rgb):
    x = (rgb.detach().float().clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    Image.fromarray(x).save(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="tr-10207-city")
    ap.add_argument("--frame", type=int, default=24)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    out = Path(args.out) if args.out else OUT / f"{args.clip}-f{args.frame}"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    model = DrivingForwardSF(args.device)
    print("loaded", time.perf_counter() - t0, flush=True)
    inp = model.load_inputs(LOGS / args.clip, args.frame)
    fields = model.predict(inp)
    print("predicted", model.report, flush=True)
    for slot, name in enumerate(OFFICIAL_NAMES):
        rgb = model.render_source(fields, slot)
        save_tensor(out / f"roundtrip-{name}.png", rgb)
    # low chase like mini-reality-view: 7.5m behind, 2.4m up, looking ahead
    sys.path.insert(0, str(ROOT / "unified"))
    from chase import camera as chase_camera
    c2e_ours, K_ours, spec = chase_camera()
    rgb = model.render_chase(fields, dict(c2e=c2e_ours, K=K_ours), 640, 360)
    save_tensor(out / "chase-old-9.94m.png", rgb)
    (out / "probe.json").write_text(json.dumps(dict(clip=args.clip, frame=args.frame, report=model.report), indent=2))
    print("wrote", out, flush=True)
