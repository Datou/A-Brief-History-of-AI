"""Visualization-only: insert the simulator's own-car geometry into Gaussian renders.

The ego vehicle is not recoverable from the six external cameras alone.  The
simulator's rendered ego pixels (truth-with-ego minus truth, identical to the
code-5 semantic mask) are therefore composited as a known 3D car asset after
the Gaussian prediction.  These images must NOT be used to compute model
reconstruction metrics; metrics stay on truth-without-ego.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(r"D:\brilliant")
CHECK = ROOT / "out/check"
FSD = CHECK / "reality-fsdchase-20261217"
ORBIT = CHECK / "reality-orbit-20261217"
FINAL = CHECK / "reality-finalview-20261217"


def tag(yaw):
    return f"yaw_{'m' if yaw < 0 else 'p'}{abs(int(round(yaw))):03d}"


def truth_dir(yaw, clip, anchor):
    base = FSD if yaw == 0 else ORBIT / tag(yaw)
    return base / f"{clip}-f{anchor}"


def add_ego(pred, truth_with, truth_without):
    p = np.asarray(Image.open(pred).convert("RGB")).copy()
    tw = np.asarray(Image.open(truth_with).convert("RGB"))
    tn = np.asarray(Image.open(truth_without).convert("RGB"))
    mask = np.any(tw != tn, axis=-1)
    if mask.any():
        p[mask] = tw[mask]
    return Image.fromarray(p), int(mask.sum())


def process_orbit():
    frames = {"tr-10207-city": {24: (25, 28), 75: (76, 79)},
              "tr-10206-town": {17: (18, 21), 75: (76, 79)}}
    for name in sorted(p.name for p in (ORBIT / "eval/pred").iterdir() if p.is_dir()):
        yawtext = name.replace("yaw_", "").replace("p", "").replace("m", "-")
        yaw = float(yawtext.lstrip("+"))
        for clip, anchors in frames.items():
            for anchor, fs in anchors.items():
                for frame in fs:
                    pred = ORBIT / "eval/pred" / name / f"{clip}-f{anchor}" / f"original-{frame:05d}.png"
                    td = truth_dir(yaw, clip, anchor)
                    tw = td / f"truth-with-ego-{frame:05d}.png"
                    tn = td / f"truth-{frame:05d}.png"
                    if not tw.exists():
                        # yaw0 uses the fsdchase truth, whose filenames exist
                        continue
                    out, count = add_ego(pred, tw, tn)
                    if count:  # occluded views have no visible ego to composite
                        out.save(pred.with_name(f"original-with-ego-{frame:05d}.png"))
        print("overlay done", name, flush=True)


def build_orbit_city24_sheet():
    yaws = [-120, -90, -60, -30, 0, 60, 90, 120, 180]
    W, H = 320, 180
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 15)
    sheet = Image.new("RGB", (W * len(yaws) + 120, H * 2 + 24), "white")
    dr = ImageDraw.Draw(sheet)
    for i, yaw in enumerate(yaws):
        t = tag(yaw)
        base = FSD if yaw == 0 else ORBIT / t
        predbase = ORBIT / "eval/pred" / t / "tr-10207-city-f24"
        for j, (kind, p) in enumerate([
            ("truth+ego", base / "tr-10207-city-f24" / "truth-with-ego-00025.png"),
            ("frozen Gauss+ego asset", predbase / "original-with-ego-00025.png")]):
            assert p.exists(), p
            sheet.paste(Image.open(p).convert("RGB").resize((W, H)), (120 + i * W, 24 + j * H))
        dr.text((120 + i * W + 4, 2), f"yaw {yaw:+d}", fill="black", font=font)
    dr.text((2, 24 + 80), "truth + own car", fill="black", font=font)
    dr.text((2, 24 + H + 80), "frozen Gauss + own car asset", fill="black", font=font)
    out = ORBIT / "orbit-city24-truth-vs-pred-with-ego.jpg"
    sheet.save(out, quality=90)
    print(out)


def build_finalview_sheets():
    cases = {"tr-10207-city": [(24, 25), (24, 28), (75, 76), (75, 79)],
             "tr-10206-town": [(17, 18), (17, 21), (75, 76), (75, 79)]}
    W, H = 414, 233
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 15)
    for clip, frames in cases.items():
        kinds = [("truth+ego", lambda a, f: FSD / f"{clip}-f{a}" / f"truth-with-ego-{f:05d}.png"),
                 ("original+ego", lambda a, f: FINAL / f"{clip}-f{a}" / f"original-with-ego-{f:05d}.png"),
                 ("temporal h20+ego", lambda a, f: FINAL / f"{clip}-f{a}" / f"temporal-h20-with-ego-{f:05d}.png"),
                 ("temporal h74+ego", lambda a, f: FINAL / f"{clip}-f{a}" / f"temporal-h74-with-ego-{f:05d}.png")]
        sheet = Image.new("RGB", (W * 4 + 120, H * len(kinds) + 24), "white")
        dr = ImageDraw.Draw(sheet)
        for c, (a, f) in enumerate(frames):
            dr.text((120 + c * W + 4, 2), f"anchor {a} -> {f}", fill="black", font=font)
        for r, (label, fn) in enumerate(kinds):
            y = 24 + r * H
            dr.text((4, y + 85), label, fill="black", font=font)
            for c, (a, f) in enumerate(frames):
                p = fn(a, f)
                assert p.exists(), p
                sheet.paste(Image.open(p).convert("RGB").resize((W, H)), (120 + c * W, y))
        out = FINAL / f"with-ego-{clip}.jpg"
        sheet.save(out, quality=90)
        print(out)


def process_finalview():
    for name in ("tr-10207-city-f24", "tr-10207-city-f75", "tr-10206-town-f17", "tr-10206-town-f75"):
        td = FSD / name
        for p in sorted((FINAL / name).glob("*.png")):
            stem = p.stem
            if stem.startswith("truth"):
                continue
            # prediction name, e.g. temporal-h74-00025 or original-00025
            parts = stem.rsplit("-", 1)
            frame = int(parts[1])
            tw = td / f"truth-with-ego-{frame:05d}.png"
            tn = td / f"truth-{frame:05d}.png"
            if not tw.exists() or not p.exists():
                continue
            out, _ = add_ego(p, tw, tn)
            out.save(p.with_name(parts[0] + "-with-ego-" + parts[1] + ".png"))
        print("final overlay", name, flush=True)


if __name__ == "__main__":
    process_finalview()
    process_orbit()
    build_orbit_city24_sheet()
    build_finalview_sheets()
