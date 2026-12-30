"""Build paired 8-frame training caches: frozen Gaussian condition -> target-view truth.

Input condition is produced causally by the FROZEN Reconstructor from prefix-only
inputs. Target RGB is simulator truth at fsd_chase_fit_v2 or its orbit, with causal CAN
future transforms; truth has no own-ego and no future leakage. No network weights
are updated here. Downsampled to 160x96 for the 31M-parameter proxy pilot.
The legacy CLI does not check visibility. Use audit_clean8.py for audited pairs.

Usage:
  python build_clean8_cache.py --truth out/check/.../truth --out out/check/.../cache
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent.parents[2]
RV = ROOT / 'capstone/reality-view'
sys.path.insert(0, str(RV / 'unified'))
from causal_data import CausalClip, prepare
from rgb_causal_model import Reconstructor
from rgb_data import device
from causal_video import conditions, geometry_view_condition
from fsd_views import orbit_camera

LOGS = Path('E:/reality-data/rgb-reviewed-20261207')
CKPT = Path('C:/Users/doggi/.codex/data/reality-causal-endpoint-v2-20261211/latest.pt')
H, W = 96, 160


def load_reconstructor():
    ck = torch.load(CKPT, map_location='cuda', weights_only=False)
    model = Reconstructor(**ck['experiment']['scene_config']).cuda().eval()
    model.load_state_dict(ck['scene'])
    return model, ck['step']


def target_from_dir(d, plan, h=H, w=W):
    frames = [int(f['frame']) for f in plan['frames']]
    assert frames == list(range(min(frames), min(frames) + 8)), frames
    images, kinds = [], []
    for fr in frames:
        im = Image.open(d / f'truth-{fr:05d}.png').convert('RGB')
        images.append(torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 255.)
        c = Image.open(d / f'classes-{fr:05d}.png').convert('RGB')
        kinds.append(torch.from_numpy(np.asarray(c)[..., 0].copy()))
    target = torch.stack([F.interpolate(im[None], size=(h, w), mode='bilinear', align_corners=False)[0] for im in images])
    kind = torch.stack([F.interpolate(k[None, None].float(), size=(h, w), mode='nearest')[0, 0].long() for k in kinds])
    return target, kind, frames


@torch.no_grad()
def query_condition(model, stream, anchor, yaw, h=H, w=W, enhanced=False):
    """Sensor prefix and user camera request only. No simulator plan or scoring frames."""
    cam = anchor % 6
    cpu, _ = prepare(stream, anchor, cam)
    data = device(cpu)
    c2e, K, _ = orbit_camera(yaw)
    override = (torch.as_tensor(c2e, dtype=torch.float32, device='cuda'),
                torch.as_tensor(K, dtype=torch.float32, device='cuda'))
    cond = geometry_view_condition(conditions(model, data, cam, frames=8, height=h, width=w,
                                              camera_override=override,
                                              multi_view=enhanced, ground_plane=enhanced))
    return cond, float(data['dt'])


@torch.no_grad()
def build_one(model, stream, d, h=H, w=W, enhanced=False):
    plan = json.loads((d / 'plan.json').read_text())
    anchor = plan['anchor']
    yaw = plan['camera'].get('yaw_deg', 0)
    _, K, spec = orbit_camera(yaw)
    if plan['camera']['preset'] != spec['preset'] or not np.allclose(K, plan['K']):
        raise ValueError('Unexpected target camera')
    cond, dt = query_condition(model, stream, anchor, yaw, h, w, enhanced=enhanced)
    cond = {k: v.detach().cpu() for k, v in cond.items()}
    target, kind, frames = target_from_dir(d, plan, h, w)
    if frames != list(range(anchor + 1, anchor + 9)):
        raise ValueError('Expected the eight frames immediately after the anchor')
    err = (cond['coarse'][0] - target).abs().mean(dim=1)       # [8,H,W]
    meta = dict(clip=plan['clip'], anchor=anchor, frames=frames, height=h, width=w,
                dt=dt, mask_fraction=float(cond['mask'].mean()),
                coarse_l1=float(err.mean()), coarse_frame_l1=[float(x.mean()) for x in err],
                target_mean=float(target.mean()), target_std=float(target.std()))
    if yaw:
        meta['yaw'] = yaw
    return dict(condition=cond, target=target, kind=kind, meta=meta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--truth', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--split', choices=['train', 'validation'], required=True)
    ap.add_argument('--reuse', action='store_true')
    ap.add_argument('--enhanced', action='store_true',
                    help='Fuse all causal RGB cameras and project the fitted LiDAR ground plane')
    a = ap.parse_args()
    truth = Path(a.truth).resolve(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    model, step = load_reconstructor()
    from render_clean8_truth import SETS
    allowed = {(clip, anchor) for clip, anchors in SETS[a.split] for anchor in anchors}
    dirs = [d for d in sorted(truth.iterdir())
            if d.is_dir() and (d / 'plan.json').exists() and (d / 'render-checks.json').exists()
            and (json.loads((d / 'plan.json').read_text())['clip'],
                 json.loads((d / 'plan.json').read_text())['anchor']) in allowed]
    streams = {}; metas = []
    for d in dirs:
        clip = json.loads((d / 'plan.json').read_text())['clip']
        if clip not in streams: streams[clip] = CausalClip(LOGS / clip)
        t0 = time.time(); meta_path = d / 'condition-meta.json'
        pt = out / f'{d.name}.pt'
        if a.reuse and meta_path.exists() and pt.exists():
            meta = json.loads(meta_path.read_text()); metas.append(meta); continue
        rec = build_one(model, streams[clip], d, enhanced=a.enhanced)
        tmp = pt.with_suffix('.pt.tmp')
        torch.save(rec, tmp); tmp.replace(pt)
        meta_path.write_text(json.dumps(rec['meta'], indent=2)); metas.append(rec['meta'])
        print('CACHE', d.name, 'sec', round(time.time() - t0, 1), 'mask', round(rec['meta']['mask_fraction'], 3),
              'coarse', round(rec['meta']['coarse_l1'], 4), flush=True)
    (out / 'index.json').write_text(json.dumps(dict(model_step=step, checkpoint=str(CKPT),
                                                    height=H, width=W, enhanced=a.enhanced,
                                                    samples=metas), indent=2))
    print('DONE', len(metas), 'samples', flush=True)


if __name__ == '__main__':
    main()
