"""Render simulator truth for the FSD orbit view bank (rotated views around ego).

Only future scoring frames (anchor+1, anchor+4) are rendered for each yaw.
Uses unchanged simulator render_reference.mjs; only target c2world0/K change.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "unified"))
from chase import camera as legacy_camera
from fsd_views import YAW_ANCHORS, orbit_camera

CHECK = HERE.parents[2] / "out/check"
OLD = CHECK / "reality-static-20261213"
OUT = CHECK / "reality-orbit-20261217"
NODE = HERE / "render_reference.mjs"
PORT = 5189
CASES = {"tr-10207-city": (24, 75), "tr-10206-town": (17, 75)}


def tag(yaw):
    return f"yaw_{'m' if yaw < 0 else 'p'}{abs(int(round(yaw))):03d}"


def make_plan(clip, anchor, yaw):
    old = json.loads((OLD / f"{clip}-f{anchor}" / "plan.json").read_text())
    old_c2e, old_K, _ = legacy_camera()
    c2e, K, spec = orbit_camera(yaw)
    convert = np.linalg.inv(old_c2e) @ c2e
    plan = json.loads(json.dumps(old))
    plan["K"] = K.tolist()
    plan["camera"] = spec
    plan["target_view"] = f"fsd_orbit_v1 yaw={yaw:+.0f}deg; anchor view fsd_chase_fit_v2"
    plan["frames"] = [f for f in plan["frames"] if f["frame"] > anchor]  # scoring frames only
    assert len(plan["frames"]) == 2
    for f in plan["frames"]:
        f["c2world0"] = (np.asarray(f["c2world0"], np.float64) @ convert).tolist()
    out = OUT / tag(yaw) / f"{clip}-f{anchor}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "plan.json").write_text(json.dumps(plan))
    return out


def render(out):
    subprocess.run(["node", str(NODE), f"--port={PORT}", f"--out={out}", f"--plan={out / 'plan.json'}"],
                   check=True, stdout=subprocess.DEVNULL)
    ck = json.loads((out / "render-checks.json").read_text())["checks"]
    assert all(c["pose_max_error"] < 1e-6 and c["intrinsic_max_error"] < 1e-6 for c in ck)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yaws", default=",".join(str(int(y)) for y in YAW_ANCHORS))
    ap.add_argument("--clips", default="tr-10207-city,tr-10206-town")
    a = ap.parse_args()
    yaws = [float(x) for x in a.yaws.split(",")]
    for clip in a.clips.split(","):
        for anchor in CASES[clip]:
            for yaw in yaws:
                if yaw == 0.0:
                    # yaw0 already rendered in out/check/reality-fsdchase-20261217
                    continue
                out = make_plan(clip, anchor, yaw)
                if not (out / "render-checks.json").exists():
                    render(out)
                    print("rendered", clip, anchor, yaw, "->", out, flush=True)
                else:
                    print("exists", out, flush=True)


if __name__ == "__main__":
    main()
