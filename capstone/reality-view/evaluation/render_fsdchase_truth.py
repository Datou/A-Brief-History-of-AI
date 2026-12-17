"""Render truth at the fitted FSD-chase target (fsd_chase_fit_v2), evaluation/supervision ready.

Uses the frozen audit/seed/anchors from the 2026-12-13 static validation plans;
only the target camera pose and K change. The simulator renderer is unmodified.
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
from fsd_chase import camera as fsd_camera

CHECK = HERE.parents[2] / "out/check"
OLD = CHECK / "reality-static-20261213"
NEW = CHECK / "reality-fsdchase-20261217"
NODE = HERE / "render_reference.mjs"
PORT = 5189


def make_plan(clip, anchor):
    src = OLD / f"{clip}-f{anchor}"
    old = json.loads((src / "plan.json").read_text())
    old_c2e, old_K, _ = legacy_camera()
    new_c2e, new_K, new_spec = fsd_camera()
    assert old["width"] == new_spec["width"] and old["height"] == new_spec["height"] == 360
    assert np.allclose(old["K"], old_K, atol=1e-4)
    convert = np.linalg.inv(old_c2e) @ new_c2e
    out = NEW / f"{clip}-f{anchor}"
    out.mkdir(parents=True, exist_ok=True)
    plan = json.loads(json.dumps(old))
    plan["K"] = new_K.tolist()
    plan["camera"] = new_spec
    plan["target_view"] = "fsd_chase_fit_v2: 17.74m behind, 5.53m up, pitch 10deg down, focal 482px@640x360"
    plan["legacy_plan"] = str(src / "plan.json")
    for f in plan["frames"]:
        f["c2world0"] = (np.asarray(f["c2world0"], np.float64) @ convert).tolist()
    (out / "plan.json").write_text(json.dumps(plan))
    return out


def render(out):
    subprocess.run(["node", str(NODE), f"--port={PORT}", f"--out={out}", f"--plan={out / 'plan.json'}"], check=True)
    checks = json.loads((out / "render-checks.json").read_text())["checks"]
    print("checks", [(c["frame"], c["pose_max_error"], c["intrinsic_max_error"]) for c in checks])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="tr-10207-city")
    ap.add_argument("--anchor", type=int, nargs="+", default=[24])
    ap.add_argument("--no-render", action="store_true")
    a = ap.parse_args()
    for anchor in a.anchor:
        out = make_plan(a.clip, anchor)
        print("plan", out)
        if not a.no_render:
            render(out)
