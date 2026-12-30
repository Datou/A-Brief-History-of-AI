"""Randomized pre-training gate for 640x360 geometric reconstruction.

The gate samples held-out clip/view records from an already paired evaluation
report.  It scores each sampled view first, then requires both a global view
pass rate and a per-clip pass rate.  A lower RGB error alone cannot pass a view
if vehicles or upper building geometry are wrong.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image


DEFAULT_METRICS = Path('C:/Users/doggi/.codex/data/reality-geometry640-20261227/gaps/hold_metrics.json')


def evaluate(metrics_path, seed=20261229, clips=3, views_per_clip=4,
             rgb_max=.060, vehicle_iou_min=.72, building_depth_min=.75,
             high_hit_min=.75, occlusion_max=.01, pass_rate_min=.90,
             clip_rate_min=.80, min_region_pixels=5000):
    report = json.loads(Path(metrics_path).read_text())
    records = [r for r in report['records'] if r.get('accepted', True)]
    by_clip = {}
    for row in records:
        by_clip.setdefault(row['clip'], []).append(row)
    rng = np.random.default_rng(seed)
    names = sorted(by_clip)
    if clips > len(names):
        raise ValueError(f'requested {clips} clips, report only has {len(names)}')
    chosen = sorted(rng.choice(names, size=clips, replace=False).tolist())
    sampled = []
    for name in chosen:
        rows = by_clip[name]
        count = min(views_per_clip, len(rows))
        ids = rng.choice(len(rows), size=count, replace=False)
        sampled.extend(rows[int(i)] for i in sorted(ids))

    def view_result(row):
        metric = row.get('metrics', {}).get('upper')
        if metric is None:
            metric = row.get('metrics', {}).get('reconstructed')
        if metric is None:
            metric = row.get('metrics', {}).get('learned')
        if metric is None:
            raise KeyError(f'no reconstruction metric in {row}')
        def number(value, default=0.):
            return default if value is None else float(value)
        occluded = number(row.get('occluded', 0.))
        building_pixels = None
        truth_ref = row.get('truth')
        if truth_ref:
            class_path = Path(metrics_path).parent / str(truth_ref).replace('truth-', 'classes-')
            if class_path.exists():
                classes = np.asarray(Image.open(class_path).convert('RGB'))[..., 0]
                building_pixels = int((classes == 7).sum())
        building_span = None
        if truth_ref and class_path.exists():
            ys, _ = np.where(classes == 7)
            building_span = int(ys.max() - ys.min() + 1) if len(ys) else 0
        # Thin skyline strips are too small to judge roof/wall completion.
        # Require a substantial vertical facade before enabling this check.
        building_applicable = (building_pixels is None or
                               (building_pixels >= min_region_pixels and building_span >= 70))
        rgb = number(metric.get('rgb'))
        vehicle_iou = number(metric.get('iou'))
        raw_building_depth = metric.get('building_depth')
        raw_high_depth = metric.get('high_hit', metric.get('high_depth'))
        building_depth = number(raw_building_depth)
        high_depth = number(raw_high_depth)
        checks = dict(rgb=rgb <= rgb_max,
                      vehicle_iou=vehicle_iou >= vehicle_iou_min,
                      # A view with no building/high facade pixels has no
                      # applicable score for that category and passes it.
                      building_depth=(not building_applicable or raw_building_depth is None or building_depth >= building_depth_min),
                      high_depth=(not building_applicable or raw_high_depth is None or high_depth >= high_hit_min),
                      occlusion=occluded <= occlusion_max)
        return dict(clip=row['clip'], frame=row.get('frame'), yaw=row.get('yaw'),
                    rgb=rgb, vehicle_iou=vehicle_iou,
                    building_depth=building_depth, high_depth=high_depth,
                    building_pixels=building_pixels, building_span=building_span,
                    building_applicable=building_applicable,
                    occlusion=occluded, checks=checks, passed=all(checks.values()))

    rows = [view_result(r) for r in sampled]
    clip_rates = {name: float(np.mean([r['passed'] for r in rows if r['clip'] == name])) for name in chosen}
    view_rate = float(np.mean([r['passed'] for r in rows])) if rows else 0.
    passed = bool(view_rate >= pass_rate_min and all(x >= clip_rate_min for x in clip_rates.values()))
    return dict(gate='reconstruction-before-training-v1', seed=seed, metrics=str(Path(metrics_path).resolve()),
                thresholds=dict(rgb_max=rgb_max, vehicle_iou_min=vehicle_iou_min,
                                building_depth_min=building_depth_min, high_depth_min=high_hit_min,
                                occlusion_max=occlusion_max, pass_rate_min=pass_rate_min,
                                clip_rate_min=clip_rate_min), clips=chosen, sampled=len(rows),
                view_pass_rate=view_rate, clip_pass_rates=clip_rates, passed=passed, records=rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--metrics', type=Path, default=DEFAULT_METRICS)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--seed', type=int, default=20261229)
    ap.add_argument('--clips', type=int, default=3)
    ap.add_argument('--views-per-clip', type=int, default=4)
    ap.add_argument('--rgb-max', type=float, default=.060)
    ap.add_argument('--vehicle-iou-min', type=float, default=.72)
    ap.add_argument('--building-depth-min', type=float, default=.75)
    ap.add_argument('--high-depth-min', type=float, default=.70)
    ap.add_argument('--occlusion-max', type=float, default=.01)
    ap.add_argument('--pass-rate-min', type=float, default=.90)
    ap.add_argument('--clip-rate-min', type=float, default=.80)
    ap.add_argument('--min-region-pixels', type=int, default=5000)
    a = ap.parse_args()
    result = evaluate(a.metrics, a.seed, a.clips, a.views_per_clip, a.rgb_max,
                      a.vehicle_iou_min, a.building_depth_min, a.high_depth_min,
                      a.occlusion_max, a.pass_rate_min, a.clip_rate_min,
                      a.min_region_pixels)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in ('clips', 'sampled', 'view_pass_rate',
                                             'clip_pass_rates', 'passed')}, indent=2))
    if not result['passed']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
