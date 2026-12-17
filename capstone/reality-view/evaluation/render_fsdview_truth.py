"""Create an evaluation-only plan for the adopted FSD-look camera and render its truth with the UNMODIFIED simulator.

Takes a previously frozen plan (same audit, seed, anchors, source cameras); only the target camera pose/K are changed.
Truth is for scoring; it is not an input to the sensor-only models.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "unified"))
from chase import camera as legacy_camera
from fsd_view import camera as fsd_camera

CHECK = HERE.parents[2] / "out/check"
OLD = CHECK / "reality-static-20261213"
NEW = CHECK / "reality-fsdview-20261217"
NODE = HERE / "render_reference.mjs"
PORT = 5189
ANCHORS = {"tr-10207-city": (24, 75), "tr-10206-town": (17, 75)}


def make_plan(clip, anchor):
    src = OLD / f"{clip}-f{anchor}"
    old = json.loads((src / "plan.json").read_text())
    old_c2e, old_K, old_spec = legacy_camera()
    new_c2e, new_K, new_spec = fsd_camera()
    assert old["width"] == new_spec["width"] and old["height"] == new_spec["height"] == 360
    assert np.allclose(old["K"], old_K, atol=1e-4)
    convert = np.linalg.inv(old_c2e) @ new_c2e
    out = NEW / f"{clip}-f{anchor}"
    out.mkdir(parents=True, exist_ok=True)
    plan = json.loads(json.dumps(old))
    plan["K"] = new_K.tolist()
    plan["camera"] = new_spec
    plan["target_view"] = "fsd_low_v1: 7.5m behind, 2.4m up, pitch 8deg down, HFOV 60deg, 640x360"
    plan["legacy_plan"] = str(src / "plan.json")
    for f in plan["frames"]:
        old_c2w = np.asarray(f["c2world0"], np.float64)
        new_c2w = old_c2w @ convert
        f["c2world0"] = new_c2w.tolist()
    (out / "plan.json").write_text(json.dumps(plan))
    return out


def render(out):
    cmd = ["node", str(NODE), f"--port={PORT}", f"--out={out}", f"--plan={out / 'plan.json'}"]
    subprocess.run(cmd, check=True)
    checks = json.loads((out / "render-checks.json").read_text())["checks"]
    print("checks", [(c["frame"], c["pose_max_error"], c["intrinsic_max_error"]) for c in checks])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="tr-10207-city")
    ap.add_argument("--anchor", type=int, nargs="+", default=[24])
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--no-render", action="store_true")
    a = ap.parse_args()
    for anchor in a.anchor:
        out = make_plan(a.clip, anchor)
        print("plan", out)
        if not a.no_render:
            render(out)
