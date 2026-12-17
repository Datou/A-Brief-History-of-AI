"""Read-only Gaussian baseline at the fitted FSD-chase target (fsd_chase_fit_v2).

Reuses the causal static-memory probe but overrides its camera and truth root:
  original : frozen Reconstructor output, no replacement
  h=0      : current-scan static surfels replace the original context
  h>0      : causal history of static surfels up to the anchor (0.12m newest voxel)
No training, no weight changes, no future input. Truth is only used in scoring.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "unified"))
import temporal_static as T
from fsd_chase import camera as final_camera

OUT = HERE.parents[2] / "out/check/reality-finalview-20261217"
TRUTH = HERE.parents[2] / "out/check/reality-fsdchase-20261217"

CASES = {
    "tr-10207-city": (24, 75),
    "tr-10206-town": (17, 75),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--histories", default="0,5,20,74")
    ap.add_argument("--clips", default="tr-10207-city,tr-10206-town")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    T.OUT = OUT
    T.TRUTH = TRUTH
    T.camera = final_camera  # temporal_static calls camera() inside run_case
    model = T.load_frozen()
    rows = []
    for clip in a.clips.split(","):
        for anchor in CASES[clip]:
            rows += T.run_case(model, clip, anchor, [int(x) for x in a.histories.split(",")])
    data = dict(evaluation_only=True, frozen_checkpoint="reality-causal-endpoint-v2-20261211/latest.pt",
                target_view="fsd_chase_fit_v2", input_boundary="prefix<=anchor; future truth scoring only",
                rows=rows)
    path = OUT / "metrics.json"
    path.write_text(json.dumps(data, indent=2))
    # means per clip/mode/history
    summary = {}
    for clip in CASES:
        sub = [r for r in rows if r["clip"] == clip]
        for mode, h in [("original", -1), ("current-static", 0), ("temporal", 5), ("temporal", 20), ("temporal", 74)]:
            g = [r for r in sub if r["mode"] == mode and r["history"] == h]
            if not g:
                continue
            keys = ("full_l1", "ground_l1", "vehicle_l1", "building_l1", "building_depth_ok", "ground_depth_ok", "building_coverage")
            summary[f"{clip}|{mode}|h={h}"] = {k: float(sum(r[k] for r in g) / len(g)) for k in keys}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    for k, v in summary.items():
        print(k, {kk: round(vv, 4) for kk, vv in v.items()}, flush=True)
    print(path)


if __name__ == "__main__":
    main()
