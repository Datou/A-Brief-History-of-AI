"""Zero-shot DrivingForward-SF on our clips at the adopted FSD-look camera.

Read-only official weights; SF mode per single frame. Scores only against the
simulator truth rendered at the same camera/frame. Never updates weights.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "unified"))
import drivingforward_probe as D
from fsd_chase import camera as target_camera

TRUTH = HERE.parents[2] / "out/check/reality-fsdchase-20261217"
OUT = HERE.parents[2] / "out/check/reality-drivingforward-20261217/eval"
CASES = {
    "tr-10207-city": [25, 28, 76, 79],
    "tr-10206-town": [18, 21, 76, 79],
}


def read_rgb(path):
    return np.asarray(Image.open(path).convert("RGB")).astype(np.float32)


def psnr(a, b):
    mse = float(np.mean((a - b) ** 2)) if a.dtype != np.uint8 else float(np.mean((a.astype(np.float32) - b) ** 2))
    if a.dtype == np.uint8:
        mse /= 255.0 ** 2
    return 10 * np.log10(1.0 / max(mse, 1e-12))


def score(pred, truth, classes):
    pred = pred.astype(np.float32)
    truth = truth.astype(np.float32)
    err = np.abs(pred - truth).mean(-1) / 255.0
    row = dict(full_l1=float(err.mean()), psnr=float(psnr(pred / 255.0, truth / 255.0)))
    for name, code in (("ground", 1), ("vehicle", 2), ("building", 7)):
        m = classes == code
        if m.any():
            row[name + "_l1"] = float(err[m].mean())
            row[name + "_pixels"] = int(m.sum())
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="tr-10207-city,tr-10206-town")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    model = D.DrivingForwardSF("cuda")
    c2e, K, spec = target_camera()
    rows = []
    frames = [(c, f) for c in a.clips.split(",") if c for f in CASES[c]]
    if a.limit:
        frames = frames[:a.limit]
    for clip, frame in frames:
        t0 = time.perf_counter()
        inp = model.load_inputs(D.LOGS / clip, frame)
        fields = model.predict(inp)
        raw = model.render_chase(fields, dict(c2e=c2e, K=K), 640, 360, bg=(0., 0., 0.))
        target_nusc = D.to_nusc_transform(c2e)
        clean = model.clean_fields(fields, target_nusc)
        cleanrgb = model.render_chase(clean, dict(c2e=c2e, K=K), 640, 360, bg=(0., 0., 0.))
        # Find the truth folder for this clip/frame (anchor is the earlier sampled frame).
        candidates = sorted(TRUTH.glob(f"{clip}-f*/truth-{frame:05d}.png"))
        assert len(candidates) == 1, candidates
        d = candidates[0].parent
        truth_img = read_rgb(d / f"truth-{frame:05d}.png")
        labels = np.asarray(Image.open(d / f"visible-{frame:05d}.png"))[..., 0]
        raw_np = (raw.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
        clean_np = (cleanrgb.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
        outdir = OUT / clip
        outdir.mkdir(exist_ok=True)
        Image.fromarray(raw_np).save(outdir / f"raw-{frame:05d}.png")
        Image.fromarray(clean_np).save(outdir / f"clean-{frame:05d}.png")
        for mode, pred in (("raw", raw_np), ("clean", clean_np)):
            row = dict(clip=clip, frame=frame, mode=mode, **score(pred, truth_img, labels))
            rows.append(row)
        print(clip, frame, "raw", rows[-2], "clean", rows[-1], "sec", time.perf_counter() - t0, flush=True)
    summary = {}
    for mode in ("raw", "clean"):
        g = [r for r in rows if r["mode"] == mode]
        summary[mode] = {k: float(np.mean([r[k] for r in g if k in r])) for k in
                         ("full_l1", "psnr", "ground_l1", "vehicle_l1", "building_l1")}
    (OUT / "report.json").write_text(json.dumps(dict(rows=rows, summary=summary,
        camera=spec, frozen_weights=str(D.WEIGHTS),
        protocol="official SF weights zero-shot; single-frame; black background; truth is simulator render at same target camera and frame"), indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
