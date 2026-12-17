"""Read-only frozen Gaussian baseline across the FSD orbit (rotated) view bank.

For each yaw in fsd_views.YAW_ANCHORS (base camera rotated about ego z), score
the frozen Reconstructor original output against the simulator truth rendered
at that same camera and frame. No training, no checkpoint changes, no future input.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "unified"))
import temporal_static as T
from fsd_views import YAW_ANCHORS, orbit_camera

CHECK = HERE.parents[2] / "out/check"
OUT = CHECK / "reality-orbit-20261217" / "eval"
TRUTH_BASE = CHECK / "reality-orbit-20261217"
TRUTH_BASE0 = CHECK / "reality-fsdchase-20261217"
CASES = {"tr-10207-city": (24, 75), "tr-10206-town": (17, 75)}


def tag(yaw):
    return f"yaw_{'m' if yaw < 0 else 'p'}{abs(int(round(yaw))):03d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yaws", default=",".join(str(int(y)) for y in YAW_ANCHORS))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    yaws = [float(x) for x in a.yaws.split(",")]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    model = T.load_frozen()
    rows = []
    for yaw in yaws:
        t = tag(yaw)
        T.OUT = out / "pred" / t
        T.OUT.mkdir(parents=True, exist_ok=True)
        T.TRUTH = TRUTH_BASE0 if yaw == 0 else TRUTH_BASE / t
        T.camera = (lambda y=yaw: orbit_camera(y))
        for clip, anchors in CASES.items():
            for anchor in anchors:
                rr = T.run_case(model, clip, anchor, [])  # original only
                for r in rr:
                    r["yaw_deg"] = yaw
                rows += rr
        print("yaw done", yaw, flush=True)
    # summary: per yaw and per clip
    keys = ("full_l1", "ground_l1", "vehicle_l1", "building_l1")
    summary = {}
    for yaw in yaws:
        t = tag(yaw)
        g = [r for r in rows if r["yaw_deg"] == yaw]
        summary[t] = {k: float(np.mean([r[k] for r in g if k in r])) for k in keys}
        for clip in CASES:
            gg = [r for r in g if r["clip"] == clip]
            summary[t][clip] = {k: float(np.mean([r[k] for r in gg if k in r])) for k in keys}
    (out / "metrics.json").write_text(json.dumps(dict(target_view="fsd_orbit_v1", view_config=orbit_camera(0)[2] | dict(yaw_deg="varied"), rows=rows, summary=summary), indent=2))
    for t, v in summary.items():
        print(t, {k: round(v[k], 4) for k in keys}, "city", round(v["tr-10207-city"]["full_l1"], 4), "town", round(v["tr-10206-town"]["full_l1"], 4), flush=True)
    print(out / "metrics.json")


if __name__ == "__main__":
    main()
