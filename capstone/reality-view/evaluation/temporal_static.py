"""Causal static-map memory probe.

Accumulates sensor-derived static surfels from frames at or before an anchor,
aligns them in the clip world frame, and renders the frozen model at its
existing chase query. It does not read simulator labels, future RGB, or
future LiDAR. This is an evaluation experiment and is not wired into training.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from check_static import DEST
from check_road_visibility import LOGS, load_frozen, prepare, device
from causal_video import future_transforms
from causal_data import CausalClip
from chase import camera
from model import render
from static_surfels import static_surfels, replace_context, replace_facades

OUT = DEST.parent / "reality-temporal-20261213"
# Truth/depth/visibility images were produced by the prior independent oracle
# replay and are used for scoring only. They never enter the probe's inputs.
TRUTH = DEST


def newest_voxels(layers, voxel=0.12):
    """Keep the newest static color per voxel, while retaining tangent splats."""
    merged = {key: torch.cat([layer[key] for layer in layers]) for key in layers[0]}
    q = torch.floor(merged["means"] / voxel).to(torch.int64).cpu().numpy()
    _, rev = np.unique(q[::-1], axis=0, return_index=True)
    keep = np.sort(len(q) - 1 - rev)
    keep = torch.as_tensor(keep, device=merged["means"].device)
    return {key: value[keep] for key, value in merged.items()}


def score_image(clip, anchor, future, rgb, depth, alpha, truth_frame, mode, history):
    root = TRUTH / f"{clip}-f{anchor}"
    out = OUT / f"{clip}-f{anchor}"
    out.mkdir(parents=True, exist_ok=True)
    truth = np.asarray(Image.open(root / f"truth-{truth_frame:05d}.png"))[:, :, :3].astype(float)
    classes = np.asarray(Image.open(root / f"visible-{truth_frame:05d}.png"))[:, :, 0]
    pred = (rgb.detach().cpu().numpy().clip(0, 1) * 255).round().astype(np.uint8)
    err = np.abs(pred.astype(float) - truth).mean(2) / 255
    z = np.asarray(Image.open(root / f"depth-{truth_frame:05d}.png")).astype(float)
    z = z[:, :, 0] * 2.56 + z[:, :, 1] * .01
    a = alpha.detach().cpu().numpy().reshape(360, 640)
    d = depth.detach().cpu().numpy().reshape(360, 640)
    close = (a >= .5) & (np.abs(d - z) < .1 + .02 * z)
    row = dict(clip=clip, anchor=anchor, frame=truth_frame, mode=mode,
               history=history, full_l1=float(err.mean()),
               alpha_coverage=float((a >= .5).mean()))
    for name, code in (("ground", 1), ("vehicle", 2), ("building", 7)):
        m = classes == code
        if m.any():
            row[name + "_l1"] = float(err[m].mean())
            row[name + "_depth_ok"] = float(close[m].mean())
            row[name + "_coverage"] = float((a[m] >= .5).mean())
            row[name + "_pixels"] = int(m.sum())
    stem = "original" if history < 0 else f"{mode}-h{history}"
    Image.fromarray(pred).save(out / f"{stem}-{truth_frame:05d}.png")
    return row


@torch.no_grad()
def run_case(model, clip, anchor, histories, stride=1, gate=False, min_z=None):
    stream = CausalClip(LOGS / clip)
    data = device(prepare(stream, anchor, anchor % 6)[0])
    assert int(data["source_frames"].max()) == anchor  # prefix-only temporal inputs
    base, _ = model(data)
    P, K, _ = camera()
    P, K = torch.as_tensor(P, device="cuda"), torch.as_tensor(K, device="cuda")
    results = []

    def render_and_score(g, offset, mode, history):
        target_frame = anchor + offset
        ego, transforms = future_transforms(data, offset * data["dt"])
        future = dict(data, K=K, width=640, height=360, transform=transforms)
        rgb, depth, alpha, _ = render(g, future, dict(view=(ego @ P).inverse()))
        return score_image(clip, anchor, offset, rgb, depth, alpha,
                           target_frame, mode, history)

    # Baseline: the frozen model with its original single-scan context.
    for offset in (1, 4):
        results.append(render_and_score(base, offset, "original", -1))

    # Cache per-frame layers so nested history windows do not recompute frames.
    cache = {}

    def layer_for(frame):
        if frame not in cache:
            hdata = device(prepare(stream, frame, frame % 6)[0])
            layer, count = static_surfels(stream, hdata, frame, bridge=False)
            cache[frame] = (layer, count)
            del hdata
        return cache[frame]

    for history in histories:
        first = max(1, anchor - history)
        frames = list(range(first, anchor + 1, stride))
        if frames[-1] != anchor:
            frames.append(anchor)
        assert max(frames) == anchor and min(frames) >= 1
        layers = []
        counts = []
        for frame in frames:
            layer, count = layer_for(frame)
            layers.append(layer)
            counts.append(count["static"])
        memory = newest_voxels(layers)
        if min_z is not None:
            keep = memory["means"][:, 2] >= min_z
            memory = {k: v[keep] for k, v in memory.items()}
        if gate:
            # Only tall/facade columns from the remembered layer replace the
            # original context; the low neural context (road) is retained.
            g = replace_facades(base, data, memory)
            mode = "gated"
        else:
            g = replace_context(base, data, memory)
            mode = "temporal" if history > 0 else "current-static"
        if min_z is not None:
            mode = f"zfilter{min_z:g}"
        for offset in (1, 4):
            row = render_and_score(g, offset, mode, history)
            row.update(first=first, stride=stride, source_frames=len(frames),
                       static_points=len(memory["means"]),
                       raw_static_points=sum(counts))
            results.append(row)
        print(clip, anchor, history, len(frames), len(memory["means"]), flush=True)
        del memory, g
        torch.cuda.empty_cache()
    cache.clear()
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="tr-10207-city")
    ap.add_argument("--anchors", default="24,75")
    ap.add_argument("--histories", default="0,5,10,20")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--suffix", default="")
    ap.add_argument("--gate", action="store_true",
                    help="replace only tall/facade columns via replace_facades")
    ap.add_argument("--min-z", type=float, default=None,
                    help="keep only remembered surfels above this world height")
    args = ap.parse_args()
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    model = load_frozen()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for anchor in [int(x) for x in args.anchors.split(",")]:
        rows += run_case(model, args.clip, anchor,
                         [int(x) for x in args.histories.split(",")], args.stride,
                         gate=args.gate, min_z=args.min_z)
    stamp = args.suffix or f"{args.clip}-h{args.anchors.replace(',', '-')}"
    path = OUT / f"{stamp}.json"
    path.write_text(json.dumps(dict(evaluation_only=True, frozen_checkpoint="reality-causal-endpoint-v2-20261211/latest.pt",
                                    input_boundary="prefix<=anchor; future truth scoring only",
                                    replacement="facades-gate" if args.gate else "full-context", rows=rows), indent=2))
    print(path)
