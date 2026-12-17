"""Build audit sheets and aggregate metrics for temporal_static.py outputs."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
CHECK = HERE.parents[2] / "out/check"
OUT = CHECK / "reality-temporal-20261213"
TRUTH = CHECK / "reality-static-20261213"
CASES = {
    "tr-10207-city": ("city", [(24, 25), (24, 28), (75, 76), (75, 79)]),
    "tr-10206-town": ("town", [(17, 18), (17, 21), (75, 76), (75, 79)]),
}
METRICS = ("full_l1", "ground_l1", "vehicle_l1", "building_l1",
           "building_depth_ok", "ground_depth_ok", "building_coverage",
           "alpha_coverage")


def font(size=15):
    for name in ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(str(Path("C:/Windows/Fonts") / name), size)
        except OSError:
            pass
    return ImageFont.load_default()


def mean(rows, key):
    return float(np.mean([r[key] for r in rows])) if rows else None


def summary(rows):
    result = {}
    for mode, history in [("original", -1), ("current-static", 0),
                          ("temporal", 5), ("temporal", 10), ("temporal", 20),
                          ("temporal", 40), ("temporal", 74)]:
        group = [r for r in rows if r["mode"] == mode and r["history"] == history]
        if not group:
            continue
        key = f"{mode}-h{history}"
        result[key] = dict(n=len(group),
                           static_points=mean(group, "static_points") if history >= 0 else None,
                           **{m: mean(group, m) for m in METRICS})
    base = {(r["anchor"], r["frame"]): r for r in rows if r["mode"] == "original"}
    paired = {}
    for history in (0, 5, 10, 20, 40, 74):
        group = [r for r in rows if r["history"] == history]
        if not group:
            continue
        paired[str(history)] = dict(n=len(group), better={})
        for m in METRICS:
            lower_is_better = m.endswith("l1")
            wins = sum((r[m] < base[(r["anchor"], r["frame"])][m]) if lower_is_better
                       else (r[m] > base[(r["anchor"], r["frame"])][m]) for r in group)
            paired[str(history)]["better"][m] = wins
    return dict(aggregate=result, paired_vs_original=paired)


def tile(path, label, w=320, h=180, header=24, fnt=None):
    img = Image.open(path).convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (w, h + header), "white")
    canvas.paste(img, (0, header))
    ImageDraw.Draw(canvas).text((5, 3), label, fill="black", font=fnt)
    return canvas


def sheet(clip, spec, rows_spec, name, w=320, h=180):
    fnt = font(15)
    frames = spec
    cols = len(frames)
    row_h = h + 24
    left = 118
    top = 26
    canvas = Image.new("RGB", (left + cols * w, top + len(rows_spec) * row_h), "white")
    draw = ImageDraw.Draw(canvas)
    for c, (anchor, frame) in enumerate(frames):
        draw.text((left + c * w + 5, 4), f"anchor {anchor} -> frame {frame}", fill="black", font=font(16))
    for r, (mode, history, label) in enumerate(rows_spec):
        y = top + r * row_h
        draw.text((5, y + 80), label, fill="black", font=font(14))
        for c, (anchor, frame) in enumerate(frames):
            if mode == "truth":
                path = TRUTH / f"{clip}-f{anchor}" / f"truth-{frame:05d}.png"
            else:
                stem = "original" if history < 0 else f"{mode}-h{history}"
                path = OUT / f"{clip}-f{anchor}" / f"{stem}-{frame:05d}.png"
            canvas.paste(tile(path, "", w, h, 24, fnt), (left + c * w, y))
    canvas.save(OUT / name, quality=92)
    print("wrote", OUT / name, canvas.size)


if __name__ == "__main__":
    all_summary = {}
    for clip, (short, frames) in CASES.items():
        rows = json.loads((OUT / f"{short}.json").read_text())["rows"]
        all_summary[clip] = summary(rows)
        sheet(clip, frames,
              [("truth", None, "truth (score only)"),
               ("original", -1, "original"),
               ("current-static", 0, "current scan only"),
               ("temporal", 74, "memory h=74")],
              f"sheet-main-{short}.jpg")
        sheet(clip, frames,
              [("original", -1, "original"),
               ("current-static", 0, "h=0 current"),
               ("temporal", 5, "h=5"),
               ("temporal", 10, "h=10"),
               ("temporal", 20, "h=20"),
               ("temporal", 40, "h=40"),
               ("temporal", 74, "h=74")],
              f"sheet-history-{short}.jpg")
    (OUT / "summary.json").write_text(json.dumps(all_summary, indent=2))
    print("wrote", OUT / "summary.json")
