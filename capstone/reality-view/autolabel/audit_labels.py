"""Evaluation only: compare sensor detections with held-out acquisition identities.

Never imported by run.py. Simulator metadata chooses checks and reference boxes,
not predicted labels. Cache raw sensor points/semantics to make paired checks exact.
"""
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from clip import Clip
from detect import Detector
from track import boxes_at


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def references(frame, catalog=None):
    ego = frame['ego']; h = ego['heading']
    vehicles = frame.get('vehicles', frame.get('traffic', []))
    result = []
    for o in vehicles + frame.get('pedestrians', []):
        dx, dz = o['x'] - ego['x'], o['z'] - ego['z']
        cls = ('motorcycle' if o.get('cls') == 'motorcycle' or o.get('type') == 'motorcycle'
               else 'pedestrian' if o['id'].startswith('pedestrian') else 'vehicle')
        x, y = dx * np.cos(h) + dz * np.sin(h), dx * np.sin(h) - dz * np.cos(h)
        if max(abs(x), abs(y)) > 28:
            continue
        result.append(dict(id=o['id'], model=o.get('model', cls), cls=cls, x=x, y=y,
                           yaw=h - o.get('heading', 0) + np.pi / 2,
                           l=o['depth'], w=o['width'], h=o.get('height', 1.7)))
    return result


def visible(ref, points):
    dx, dy = points[:, 0] - ref['x'], points[:, 1] - ref['y']
    c, s = np.cos(ref['yaw']), np.sin(ref['yaw'])
    u, v = dx * c + dy * s, -dx * s + dy * c
    inside = ((abs(u) < ref['l'] / 2 + .08) & (abs(v) < ref['w'] / 2 + .08) &
              (points[:, 2] > .25) & (points[:, 2] < ref['h'] + .15))
    return int(inside.sum())


def match(refs, dets):
    costs = np.full((len(refs), len(dets)), 1e6)
    for i, r in enumerate(refs):
        c, s = np.cos(r['yaw']), np.sin(r['yaw'])
        for j, d in enumerate(dets):
            dx, dy = d['x'] - r['x'], d['y'] - r['y']
            u, v = abs(dx * c + dy * s), abs(-dx * s + dy * c)
            # Allow a visible front/side face to be offset from the true centre.
            if u <= r['l'] / 2 + .5 and v <= r['w'] / 2 + .5:
                costs[i, j] = np.hypot(dx, dy)
    a, b = linear_sum_assignment(costs)
    return {int(i): dets[j] for i, j in zip(a, b) if costs[i, j] < 1e6}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--clips', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--cache', required=True)
    ap.add_argument('--stride', type=int, default=10)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--labels', action='store_true', help='验收整段自动轨迹而非单帧检测')
    ap.add_argument('--labels-dir', help='验收候选标注目录，原始传感器与参考文件仍取自片段')
    ap.add_argument('--geometry-clusters', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--baseline-detector', help='只读旧版detect.py快照，进行同帧对照')
    a = ap.parse_args()
    cache, out = Path(a.cache), Path(a.out)
    cache.mkdir(parents=True, exist_ok=True); out.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(a.threads)
    detector = None if a.labels else Detector(a.device)
    if a.baseline_detector:
        spec = importlib.util.spec_from_file_location('baseline_detector', a.baseline_detector)
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        detector = module.Detector(a.device)
    cases = []
    for path in map(Path, a.clips):
        idx = read(path / 'index.json')
        metadata = read(path / ('_coverage.json' if (path / '_coverage.json').exists() else '_audit_labels.json'))
        clip = Clip(str(path))
        label_path = Path(a.labels_dir) / path.name / 'autolabel.json' if a.labels_dir else path / 'autolabel.json'
        labels = read(label_path) if a.labels else None
        for f in range(0, clip.n, a.stride):
            cached = cache / f'{path.name}-{f:05d}.npz'
            if a.labels:
                points, sem = clip.points(f), None
            elif cached.exists():
                with np.load(cached) as saved: points, sem = saved['points'], saved['sem']
            else:
                points = clip.points(f); sem = detector.semantics(clip, f, points)
                np.savez_compressed(cached, points=points, sem=sem)
            # Cache contains sensor predictions only, never reference identities.
            if labels:
                pose = np.array(labels['poses'][f]); c, s = np.cos(pose[2]), np.sin(pose[2])
                dets = []
                for t, x, y, yaw in boxes_at(labels['tracks'], f):
                    dx, dy = x - pose[0], y - pose[1]
                    dets.append(dict(cls=t['cls'], x=dx * c + dy * s, y=-dx * s + dy * c,
                                     yaw=yaw - pose[2], l=t['l'], w=t['w'], h=t['h'], track_id=t['id']))
            else:
                if a.baseline_detector:
                    class SensorFrame:
                        lidar = clip.lidar
                        def points(self, i): return points
                    detector.semantics = lambda clip, i, pts: sem
                    dets = detector.detect(SensorFrame(), f)[0]
                else:
                    dets = detector.instances(points, sem, clip.lidar['mountAhead'], geometry_clusters=a.geometry_clusters)
            refs = references(metadata['frames'][f])
            refs = [r for r in refs if visible(r, points) >= 32]
            matches = match(refs, dets)
            for i, r in enumerate(refs):
                d = matches.get(i)
                cases.append(dict(clip=str(path), frame=f, reference=r, detection=d,
                                  correct=d is not None and d['cls'] == r['cls']))
        print(path.name, 'cases', len(cases), flush=True)
    summary = {}
    for cls in ('vehicle', 'motorcycle', 'pedestrian'):
        rows = [r for r in cases if r['reference']['cls'] == cls]
        summary[cls] = dict(n=len(rows), correct=sum(r['correct'] for r in rows),
                            predictions=dict(Counter(r['detection']['cls'] if r['detection'] else 'missed' for r in rows)))
    identities = {}
    if a.labels:
        for case in cases:
            key = case['clip'] + '/' + case['reference']['id']
            item = identities.setdefault(key, dict(cls=case['reference']['cls'], model=case['reference']['model'],
                                                   visible=0, correct=0, track_ids=[]))
            item['visible'] += 1; item['correct'] += int(case['correct'])
            if case['detection']:
                item['track_ids'].append(case['detection']['track_id'])
        for item in identities.values():
            ids = item.pop('track_ids')
            item['switches'] = sum(a != b for a, b in zip(ids, ids[1:]))
            item['tracks'] = sorted(set(ids))
    out.write_text(json.dumps(dict(summary=summary, identities=identities, cases=cases), indent=1), encoding='utf-8')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__': main()
