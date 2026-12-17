"""Sensor-supported acquisition coverage. Never imported by training code.

New clips: use simulator identities ONLY to inventory acquisition; count actual
LiDAR first returns inside each footprint, projected into the logged cameras.
Old clips: report automatic track estimates separately; model identities unknown.
"""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'autolabel'))
from clip import Clip  # noqa: E402


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def row(clip, identity, kind, model, source):
    return dict(clip=str(clip), id=identity, kind=kind, model=model, source=source,
                seconds=0., bins=[0.] * 8, distances=[], elevations=[], frames=[])


def observe(r, frame, dt, az, distance, elevation):
    r['seconds'] += dt
    r['bins'][int(np.floor((az + 22.5) % 360 / 45))] += dt
    r['distances'].append(distance)
    r['elevations'].append(elevation)
    r['frames'].append(frame)


def finish(r):
    r['seconds'] = round(r['seconds'], 2)
    r['bins'] = [round(x, 2) for x in r['bins']]
    r['azimuth_bins'] = [i * 45 for i, x in enumerate(r['bins']) if x >= .5]
    for src, dst in [('distances', 'distance_m'), ('elevations', 'elevation_deg')]:
        values = r.pop(src)
        r[dst] = [round(min(values), 1), round(max(values), 1)] if values else None
    return r


def frame_dt(idx):
    ts = np.array([f['t'] for f in idx['frames']])
    # Do not count gaps or duplicated timestamps as useful footage.
    return np.maximum(0, np.minimum(np.diff(ts, append=ts[-1] + 1 / idx['hz']), 1 / idx['hz']))


def in_cameras(points, calib, kind):
    for cal in calib:
        ext = np.vstack([np.asarray(cal['c2e']), [0, 0, 0, 1]])
        inv = np.linalg.inv(ext)
        pc = points @ inv[:3, :3].T + inv[:3, 3]
        pc = pc[pc[:, 2] > .3]
        if len(pc) < 8:
            continue
        focal = cal['h'] / 2 / np.tan(np.radians(cal['fovY']) / 2)
        uv = pc[:, :2] / pc[:, 2:3] * focal + [cal['w'] / 2, cal['h'] / 2]
        uv = uv[(uv[:, 0] >= 0) & (uv[:, 0] < cal['w']) & (uv[:, 1] >= 0) & (uv[:, 1] < cal['h'])]
        if len(uv) >= (20 if kind == 'building' else 8):
            span = np.ptp(uv, axis=0)
            if span[0] >= 12 and span[1] >= 24:
                return True
    return False


def exact_clip(path, stride):
    clip = Clip(str(path))
    cov = read(path / '_coverage.json')
    if len(cov['frames']) != clip.n:
        raise ValueError(f'Incomplete coverage telemetry: {path}')
    dt = frame_dt(clip.idx)
    objects = {}
    invalid = sum(not f['gpu'] for f in cov['frames'])
    for f in range(0, clip.n, stride):
        fr = cov['frames'][f]
        if not fr['gpu']:
            continue  # Box-proxy fallback is not evidence of visible mesh geometry.
        ego = fr['ego']
        h = ego['heading']
        points = clip.points(f)[:, :3]
        points = points[(points[:, 2] > .15) & (points[:, 2] < 50)]
        wx = ego['x'] + points[:, 0] * np.cos(h) + points[:, 1] * np.sin(h)
        wz = ego['z'] + points[:, 0] * np.sin(h) - points[:, 1] * np.cos(h)
        for o in cov['catalog']['instances'] + fr['vehicles']:
            distance = np.hypot(o['x'] - ego['x'], o['z'] - ego['z'])
            if distance > 80 or distance < 1:
                continue
            r = objects.setdefault(o['id'], row(path, o['id'], o['kind'], o['model'], 'acquisition_inventory'))
            angle = o['heading']
            dx, dz = wx - o['x'], wz - o['z']
            right = dx * np.cos(angle) + dz * np.sin(angle)
            ahead = dx * np.sin(angle) - dz * np.cos(angle)
            inside = ((np.abs(right) <= o['width'] / 2 + .08) &
                      (np.abs(ahead) <= o['depth'] / 2 + .08) & (points[:, 2] <= o['height'] + .08))
            if not in_cameras(points[inside], clip.calib, o['kind']):
                continue
            az = np.degrees(np.arctan2(ego['x'] - o['x'], o['z'] - ego['z']) - angle) % 360
            elevation = np.degrees(np.arctan2(clip.lidar['mountHeight'] - o['height'] / 2, distance))
            # Resolution is stride/hz, not a claim of exact continuous visibility.
            observe(r, f, float(dt[f:min(f + stride, clip.n)].sum()), az, distance, elevation)
    catalog = [('vehicle', o['model']) for o in cov['catalog']['vehicles']]
    catalog += [('building', name) for name in cov['catalog']['buildings']]
    return [finish(r) for r in objects.values()], catalog, invalid


def legacy_clip(path, idx):
    label_path = path / 'autolabel.json'
    if not label_path.exists() or not idx['frames']:
        return []
    al = read(label_path)
    poses = np.asarray(al['poses'])
    dt = frame_dt(idx)
    result = []
    # Smoothed/interpolated track length is not visibility. Require a matched
    # detection in the actual frame, assigning each detection at most once.
    candidates = defaultdict(list)
    objects = {}
    for t in al['tracks']:
        if t.get('nobs', 0) < 3:
            continue
        objects[t['id']] = row(path, t['id'], t['cls'], 'unknown', 'automatic_track_estimate')
        for k, f in enumerate(t['frames']):
            if f >= len(dt):
                continue
            x, y, yaw = poses[f]
            dx, dy = t['x'][k] - x, t['y'][k] - y
            ex, ey = dx * np.cos(yaw) + dy * np.sin(yaw), -dx * np.sin(yaw) + dy * np.cos(yaw)
            for j, d in enumerate(al['detections'][f]):
                cost = np.hypot(ex - d['x'], ey - d['y'])
                if d['cls'] == t['cls'] and d.get('npts', 0) >= 32 and cost < 1.5:
                    candidates[f].append((cost, j, t['id'], k, t))
    for f, pairs in candidates.items():
        used_det, used_track = set(), set()
        for _, j, tid, k, t in sorted(pairs, key=lambda p: p[0]):
            if j in used_det or tid in used_track:
                continue
            used_det.add(j); used_track.add(tid)
            dx, dy = poses[f, 0] - t['x'][k], poses[f, 1] - t['y'][k]
            dist = np.hypot(dx, dy)
            az = np.degrees(np.arctan2(dy, dx) - t['yaw'][k]) % 360
            # No camera pixel/occlusion check in historical detection estimates.
            observe(objects[tid], f, float(dt[f]), az, dist, np.degrees(np.arctan2(idx['lidar']['mountHeight'] - t['h'] / 2, dist)))
    for r in objects.values():
        result.append(finish(r))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--roots', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--stride', type=int, default=5)
    ap.add_argument('--seconds', type=float, default=30)
    ap.add_argument('--footage-seconds', type=float, default=20)
    ap.add_argument('--bin-seconds', type=float, default=1)
    ap.add_argument('--clips', type=int, default=3)
    ap.add_argument('--bins', type=int, default=4)
    a = ap.parse_args()
    if a.stride < 1:
        ap.error('--stride must be >= 1')
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    instances, inventory, catalog, timing = [], [], set(), {}
    for root in dict.fromkeys(str(Path(r).resolve()) for r in a.roots):
        for path in sorted(Path(root).iterdir()):
            if not (path / 'index.json').exists():
                continue
            idx = read(path / 'index.json')
            info = dict(path=str(path), frames=len(idx['frames']), seconds=round(len(idx['frames']) / idx['hz'], 2),
                        crashed=idx.get('crashed'),
                        labeled=(path / 'autolabel.json').exists(), exact=(path / '_coverage.json').exists(),
                        student_ready=all((path / p).exists() for p in ['autolabel.json', 'teacher/orbit.json', 'teacher/metrics.json', 'student_latents.npz']))
            if info['frames'] and info['exact']:
                timing[str(path)] = frame_dt(idx)
                cache = out / (path.name + '-coverage-cache.json')
                signature = [str(path), (path / '_coverage.json').stat().st_mtime_ns, (path / 'ranges.bin').stat().st_mtime_ns, a.stride, 1]
                saved = read(cache) if cache.exists() else {}
                if saved.get('signature') == signature:
                    rows, names, invalid = saved['rows'], saved['catalog'], saved['invalid']
                else:
                    rows, names, invalid = exact_clip(path, a.stride)
                    cache.write_text(json.dumps(dict(signature=signature, rows=rows, catalog=names, invalid=invalid)), encoding='utf-8')
                instances.extend(rows); catalog.update(tuple(n) for n in names)
                info['gpu_invalid_frames'] = invalid
            else:
                instances.extend(legacy_clip(path, idx))
            inventory.append(info)
            print(path.name, info['frames'], 'exact' if info['exact'] else 'legacy', flush=True)
    training_clips = {i['path'] for i in inventory if i['frames'] >= 60 and i['exact']
                      and not i.get('gpu_invalid_frames', 0) and Path(i['path']).name.startswith(('tr-', 'hw-'))}
    models = []
    for kind, model in sorted(catalog, key=lambda item: (item[0] != 'vehicle', item[1])):
        rows = [r for r in instances if r['source'] == 'acquisition_inventory' and r['kind'] == kind and r['model'] == model
                and r['clip'] in training_clips]
        bins = np.sum([r['bins'] for r in rows], axis=0) if rows else np.zeros(8)
        clips = {r['clip'] for r in rows if r['seconds'] > 0}
        seconds = sum(r['seconds'] for r in rows)
        unique_frames = {(r['clip'], f) for r in rows for f in r['frames']}
        footage = sum(float(timing[p][f:f + a.stride].sum()) for p, f in unique_frames)
        active = [i * 45 for i, s in enumerate(bins) if s + 1e-6 >= a.bin_seconds]
        missing = [i * 45 for i in range(8) if i * 45 not in active]
        gaps = []
        if seconds + 1e-6 < a.seconds: gaps.append('duration')
        if footage + 1e-6 < a.footage_seconds: gaps.append('unique-duration')
        if len(clips) < a.clips: gaps.append('clips')
        if len(active) < a.bins: gaps.append('angles')
        if kind == 'vehicle' and any(az not in active for az in (0, 180)): gaps.append('front-rear')
        models.append(dict(kind=kind, model=model, object_seconds=round(seconds, 2), footage_seconds=round(footage, 2), clips=len(clips),
                           instances=sum(r['seconds'] > 0 for r in rows), azimuth_bins=active,
                           bin_seconds=np.round(bins, 2).tolist(), missing_bins=missing, gaps=gaps,
                           distance_m=[min(r['distance_m'][0] for r in rows if r['distance_m']), max(r['distance_m'][1] for r in rows if r['distance_m'])] if any(r['distance_m'] for r in rows) else None,
                           elevation_deg=[min(r['elevation_deg'][0] for r in rows if r['elevation_deg']), max(r['elevation_deg'][1] for r in rows if r['elevation_deg'])] if any(r['elevation_deg'] for r in rows) else None))
    data = dict(criteria=dict(seconds=a.seconds, footage_seconds=a.footage_seconds, clips=a.clips, bins=a.bins, bin_seconds=a.bin_seconds, stride=a.stride,
                              minimum_frames=60, require_mesh_lidar=True, vehicle_front_rear=True),
                inventory=inventory, models=models, instances=instances)
    (out / 'coverage.json').write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding='utf-8')
    fields = ['kind', 'model', 'object_seconds', 'footage_seconds', 'clips', 'instances', 'azimuth_bins', 'bin_seconds', 'missing_bins', 'gaps', 'distance_m', 'elevation_deg']
    with (out / 'models.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fields); writer.writeheader(); writer.writerows(models)
    fields = ['clip', 'id', 'kind', 'model', 'source', 'seconds', 'bins', 'azimuth_bins', 'distance_m', 'elevation_deg']
    with (out / 'instances.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fields, extrasaction='ignore'); writer.writeheader(); writer.writerows(instances)
    lines = ['# Reality View 素材覆盖台账', '',
             f"日志共 {len(inventory)} 段、{sum(i['seconds'] for i in inventory):.1f} 秒；可追溯车型/建筑身份 {sum(i['exact'] for i in inventory)} 段。", '',
             '工作门槛（用于补采排序，不代表重建质量保证）：每模型至少 '
             f'{a.seconds:g} 物体秒、{a.footage_seconds:g} 去重画面秒、{a.clips} 个片段、{a.bins}/8 个方位，每方位至少 {a.bin_seconds:g} 秒。', '',
             '型号达标数只计≥60帧、全部使用网格首回波的 tr-/hw- 训练片段，排除探针和评测片段。物体秒按实例累计；同帧六路相机只计一次，多辆同时出现会累计。方位按目标局部坐标，每45°一格；'
             '车辆0°为前方，建筑0°为资产局部-Z方向，并非语义正门。俯仰角和距离范围见 coverage.json 的实例行。', '',
             f'新片段每{a.stride}帧抽样，要求GPU首回波、非地面点、相机内回波跨度≥12×24像素；'
             '仍是框内可见性的近似，不能代替逐图人工验收。旧片段缺乏身份，仅提供自动检测匹配估计，不能算入具体型号达标数；'
             '旧轨迹方向可能有180°歧义。', '',
             '|类别|型号|物体秒|去重画面秒|片段数|方位(°)|缺口|', '|---|---|---:|---:|---:|---|---|']
    for m in models:
        lines.append(f"|{m['kind']}|{m['model']}|{m['object_seconds']}|{m['footage_seconds']}|{m['clips']}|{m['azimuth_bins']}|{','.join(m['gaps']) or '达到工作门槛'}|")
    lines += ['', '## 历史素材自动轨迹估计（含检测误差，非具体车型统计）', '', '|类别|轨迹段数|匹配检测物体秒|', '|---|---:|---:|']
    old = [r for r in instances if r['source'] == 'automatic_track_estimate']
    for kind in sorted({r['kind'] for r in old}):
        rows = [r for r in old if r['kind'] == kind]
        lines.append(f"|{kind}|{len(rows)}|{sum(r['seconds'] for r in rows):.1f}|")
    (out / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps(dict(clips=len(inventory), model_types=len(models), below_target=sum(bool(m['gaps']) for m in models),
                          ready=sum(i['student_ready'] for i in inventory)), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
