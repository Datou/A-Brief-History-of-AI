"""Strict ego-visibility audit for rotated orbit truth.

For each rendered view:
  1. visible ego mask = pixels differing between truth-with-ego and truth.
  2. full ego silhouette = render_ego_probe.mjs's ego-full-*.png (only player
     meshes rendered, all occluders hidden).
  3. occlusion = 1 - |visible & full| / |full|.
A view is 'fully clear' only if occlusion <= 0.01.  This captures building,
pole, tree and traffic occluders, not only "ego has some visible pixels".

Inputs: out/check/reality-orbit-20261217/{yaw_*}/... and .../ego-check/...
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parents[2] / "out/check/reality-orbit-20261217"
CLEAR_THRESHOLD = 0.01


def audit(root=ROOT, threshold=CLEAR_THRESHOLD):
    rows = []
    for tagdir in sorted(root.glob("yaw_*")):
        tag = tagdir.name
        if not tagdir.is_dir():
            continue
        yaw = float(tag.replace("yaw_", "").replace("p", "").replace("m", "-"))
        for d in sorted(tagdir.iterdir()):
            if not d.is_dir() or not (d / "truth-00025.png").exists() and not list(d.glob("truth-0*.png")):
                continue
            for p in sorted(d.glob("truth-0*.png")):
                fr = p.stem.split("-")[-1]
                tw = np.asarray(Image.open(d / f"truth-with-ego-{fr}.png").convert("RGB"))
                tn = np.asarray(Image.open(d / f"truth-{fr}.png").convert("RGB"))
                visible = np.any(tw != tn, axis=-1)
                fullpath = root / "ego-check" / tag / d.name / f"ego-full-{fr}.png"
                full = np.asarray(Image.open(fullpath).convert("RGB"))[..., 0] > 0
                n = int(full.sum())
                hit = int((full & visible).sum())
                rows.append(dict(yaw=yaw, case=d.name, frame=fr, full=n,
                                 visible=int(visible.sum()),
                                 occluded=round(1 - hit / max(n, 1), 6),
                                 clear=bool(1 - hit / max(n, 1) <= threshold)))
    return rows


if __name__ == "__main__":
    rows = audit()
    (ROOT / "occlusion.json").write_text(json.dumps(rows, indent=2))
    print("frames", len(rows), "clear", sum(r["clear"] for r in rows), "of", len(rows))
    for r in sorted(rows, key=lambda x: -x["occluded"])[:15]:
        print(r)
