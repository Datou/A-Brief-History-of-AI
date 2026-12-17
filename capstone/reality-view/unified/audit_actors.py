"""Evaluation ONLY: inventory identities group sensor-supported reconstruction checks.

Never imported by model/data/train. Simulator boxes identify evaluation subjects;
their geometry, names and poses never enter the reconstructor or its training loss.
"""
import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy import ndimage

from data import Clip, fingerprint, project
from model import VERSION, Reconstructor, render, target_to_device, to_device
from train import read_episode, verify_sensors

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'autolabel'))
from audit_labels import references  # noqa: E402; evaluation-only module


def subject_points(ref, points):
    dx, dy = points[:, 0] - ref['x'], points[:, 1] - ref['y']
    c, s = np.cos(ref['yaw']), np.sin(ref['yaw'])
    return ((np.abs(dx * c + dy * s) < ref['l'] / 2 + .08)
            & (np.abs(-dx * s + dy * c) < ref['w'] / 2 + .08)
            & (points[:, 2] > .12) & (points[:, 2] < ref['h'] + .15))


def sensor_projections(points, calibration, K, width, height):
    """Fixed evaluation pixels from raw LiDAR/camera calibration, not fitted poses.

    A label/odometry repair must not move the evaluation mask or its occlusion
    threshold. Inputs use the same native range filter as episode target depth.
    """
    result = {}
    eligible = (points[:, 3] > 1.) & (points[:, 3] < 48.)
    for cam, cal in enumerate(calibration):
        c2e = np.vstack([cal['c2e'], [0., 0., 0., 1.]])
        uv, z, valid = project(points[:, :3], np.linalg.inv(c2e), K, width, height)
        ids = np.flatnonzero(valid & eligible)
        ids = ids[np.argsort(z[ids], kind='stable')]
        pixel = uv[ids, 1].astype(int) * width + uv[ids, 0].astype(int)
        _, first = np.unique(pixel, return_index=True)
        ids = ids[first]
        depth = np.full((height, width), np.inf, np.float32)
        u, v = uv[ids].astype(int).T
        depth[v, u] = z[ids]
        result[cam] = (uv, z, valid, depth)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--split', choices=['all', 'train', 'validation', 'test'], default='all')
    ap.add_argument('--max-rows', type=int)
    args = ap.parse_args()
    torch.set_num_threads(2)
    run, out = Path(args.run), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    split = json.loads((run / 'data_manifest.json').read_text(encoding='utf-8'))
    ck = torch.load(run / 'best.pt', weights_only=False, map_location='cuda')
    checkpoint_hash = fingerprint(run / 'best.pt')
    if ck['version'] != VERSION:
        raise ValueError('Incompatible checkpoint')
    model = Reconstructor(**ck['config']).cuda(); model.load_state_dict(ck['model']); model.eval()
    surfaces = bool(ck.get('surfaces', split['configuration'].get('surfaces', False)))
    pixel_footprints = bool(ck.get('pixel_footprints', False))
    context_pixels = ck.get('context_pixels')
    rows = [dict(row, split=s) for s in ('train', 'validation', 'test') for row in split[s]]
    if args.split != 'all':
        rows = [r for r in rows if r['split'] == args.split]
    if args.max_rows:
        rows = rows[:args.max_rows]
    cases, missing = [], []
    expected_models = set()
    cache = {}
    verified = {}
    with torch.no_grad():
        for index, row in enumerate(rows):
            raw = read_episode(row, surfaces=surfaces, verified_sensors=verified,
                               pixel_footprints=pixel_footprints,context_pixels=context_pixels); directory = Path(raw['clip'])
            if raw['clip'] not in cache:
                clip = Clip(raw['clip'])
                sidecar = directory / '_coverage.json'
                if not sidecar.exists():
                    sidecar = directory / '_audit_labels.json'
                metadata = json.loads(sidecar.read_text(encoding='utf-8'))
                labels = json.loads((directory / 'autolabel.json').read_text(encoding='utf-8'))
                cache[raw['clip']] = clip, metadata, labels
                expected_models.update(v['model'] for v in metadata.get('catalog', {}).get('vehicles', []))
            clip, metadata, labels = cache[raw['clip']]
            frame = raw['frame']; pts = clip.points(frame)
            refs = references(metadata['frames'][frame])
            episode = to_device(raw, 'cuda')
            gs = model(episode)
            rendered = {}
            projections = sensor_projections(pts, clip.calib, raw['K'].numpy(), raw['width'], raw['height'])
            baseline = model(episode, baseline=True)
            baseline_rendered = {}
            for cam, target in enumerate(raw['targets']):
                rgb, _, _, ownership = render(gs, episode, target_to_device(target, 'cuda'))
                rendered[cam] = rgb.clamp(0, 1).cpu().numpy(), ownership.cpu().numpy()
                rgb0, _, _, own0 = render(baseline, episode, target_to_device(target, 'cuda'))
                baseline_rendered[cam] = rgb0.clamp(0, 1).cpu().numpy(), own0.cpu().numpy()
            for ref in refs:
                inside = subject_points(ref, pts)
                if int(inside.sum()) < 32:
                    continue
                views = []
                for cam, target in enumerate(raw['targets']):
                    uv, depth, valid, first_depth = projections[cam]
                    ids = np.flatnonzero(valid & inside)
                    if len(ids) < 16:
                        continue
                    u, v = uv[ids].astype(int).T
                    first = first_depth[v, u]
                    take = depth[ids] <= first + .15
                    u, v = u[take], v[take]
                    if len(u) < 16:
                        continue
                    bounds = [int(u.min()), int(v.min()), int(u.max()) + 1, int(v.max()) + 1]
                    if bounds[2] - bounds[0] < 12 or bounds[3] - bounds[1] < 20:
                        continue
                    mask = np.zeros((raw['height'], raw['width']), bool); mask[v, u] = True
                    mask = ndimage.binary_dilation(mask, iterations=1)
                    views.append((int(mask.sum()), cam, mask, bounds))
                if not views:
                    missing.append({'clip': row['clip'], 'frame': frame, 'model': ref['model'],
                                    'reason': 'insufficient visible pixel extent', 'split': row['split']})
                    continue
                _, cam, mask, bounds = max(views, key=lambda x: x[0])
                gt = raw['targets'][cam]['rgb'].numpy() / 255.
                pred, ownership = rendered[cam]
                mse = float(np.square(pred - gt).mean(-1)[mask].mean())
                pred0, ownership0 = baseline_rendered[cam]
                mse0 = float(np.square(pred0 - gt).mean(-1)[mask].mean())
                cls = {'vehicle': 2, 'motorcycle': 3, 'pedestrian': 4}[ref['cls']]
                case = {'clip': row['clip'], 'frame': frame, 'near': row.get('near', False),
                        'split': row['split'], 'id': ref['id'], 'model': ref['model'], 'cls': ref['cls'],
                        'cam': cam, 'pixels': int(mask.sum()), 'bounds': bounds,
                        'psnr': -10 * math.log10(max(mse, 1e-10)),
                        'psnr_baseline': -10 * math.log10(max(mse0, 1e-10)),
                        'coverage': float(ownership[..., cls - 1][mask].mean()),
                        'coverage_baseline': float(ownership0[..., cls - 1][mask].mean()), 'episode': row['path']}
                case['delta_psnr'] = case['psnr'] - case['psnr_baseline']
                cases.append(case)
                # Keep a small bank per model; always replace the least useful bank entry
                # with a worse case so the contact sheet shows failures, not cherry-picked successes.
                bank = out / 'subjects'; bank.mkdir(exist_ok=True)
                label = ''.join(c if c.isalnum() or c in '-_' else '_' for c in ref['model'])
                x0, y0, x1, y1 = bounds
                margin = 4; x0=max(0,x0-margin); y0=max(0,y0-margin)
                x1=min(raw['width'],x1+margin); y1=min(raw['height'],y1+margin)
                pair = Image.new('RGB', ((x1-x0)*2, y1-y0))
                pair.paste(Image.fromarray((gt[y0:y1,x0:x1]*255).astype('uint8')), (0,0))
                pair.paste(Image.fromarray((pred[y0:y1,x0:x1]*255).astype('uint8')), (x1-x0,0))
                existing = [c for c in cases[:-1] if c['model']==ref['model'] and c['split']==row['split']]
                if not existing or case['psnr'] < min(c['psnr'] for c in existing):
                    pair.save(bank / f'{row["split"]}-{label}-worst.png')
            del episode, gs, baseline
            print(f'{index+1}/{len(rows)} {row["clip"]} f{frame}: {len(cases)} subjects', flush=True)
    verify_sensors(verified)
    grouped = defaultdict(list)
    for c in cases:
        grouped[c['model']].append(c)
    models = {}
    for name, values in grouped.items():
        models[name] = {'n': len(values), 'classes': sorted({c['cls'] for c in values}),
                        'clips': len({c['clip'] for c in values}),
                        'psnr_median': float(np.median([c['psnr'] for c in values])),
                        'psnr_p10': float(np.percentile([c['psnr'] for c in values], 10)),
                        'coverage_p10': float(np.percentile([c['coverage'] for c in values], 10)),
                        'delta_psnr_median': float(np.median([c['delta_psnr'] for c in values])),
                        'worst': min(values, key=lambda c:c['psnr'])}
    splits = {}
    for name in ('train', 'validation', 'test'):
        values = [c for c in cases if c['split'] == name]
        splits[name] = {'observations': len(values),
                        'unique_subject_frames': len({(c['clip'],c['frame'],c['id']) for c in values}),
                        'models': sorted({c['model'] for c in values}),
                        'classes': {cls: {'n': len([c for c in values if c['cls']==cls]),
                                         'psnr_median': float(np.median([c['psnr'] for c in values if c['cls']==cls]))}
                                    for cls in ('vehicle','motorcycle','pedestrian') if any(c['cls']==cls for c in values)}}
    result = {'version': VERSION, 'step': ck['step'], 'checkpoint_hash': checkpoint_hash,
              'projection_protocol': 'native-sensors-v1',
              'surfaces':surfaces,'pixel_footprints':pixel_footprints,
              'context_pixels':context_pixels,
              'actor_textures':bool(ck.get('actor_textures',False)),
              'motion_consistency':bool(ck.get('motion_consistency',False)),
              'motion_code_hash':ck.get('motion_code_hash'),
              'windows': len(rows), 'cases': cases,
              'models': models, 'splits': splits, 'missing_models': sorted(expected_models - set(models)),
              'excluded': missing,
              'note': 'Evaluation identities only. Sensor-positive pixels, not full silhouettes; train cases are diagnostic, not generalization.'}
    (out/'audit.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    lines=['# 全主体覆盖抽检', '', f'窗口 {len(rows)}，可见主体观测 {len(cases)}，型号/类别 {len(models)}。', '',
           '训练片段仅诊断，不作泛化成绩。参考身份只用于评测；像素范围不足的主体保留缺口。', '',
           '|型号/类别|次数|片段|PSNR中位数|PSNR低10分位|覆盖低10分位|', '|---|---:|---:|---:|---:|---:|']
    for name, m in sorted(models.items(),key=lambda item:item[1]['psnr_p10']):
        lines.append(f'|{name}|{m["n"]}|{m["clips"]}|{m["psnr_median"]:.2f}|{m["psnr_p10"]:.2f}|{m["coverage_p10"]:.3f}|')
    lines += ['', '尚无足够可见检查的型号：'+(', '.join(result['missing_models']) or '无'), '',
              '不能从这张表宣称所有主体达到参考画质；需要逐项查看 `subjects/*-worst.png`。']
    lines += ['', '## 划分边界', '', '|划分|窗口观测|去重主体帧|型号/类别数|', '|---|---:|---:|---:|']
    for name, s in splits.items():
        lines.append(f'|{name}|{s["observations"]}|{s["unique_subject_frames"]}|{len(s["models"])}|')
    lines += ['', '普通窗口和近时窗口可共享同一主体帧；二者是不同源输入，不是独立主体。',
              '新素材旁路未记录行人身份，行人参考仅来自三段历史评测日志；训练行人没有完整身份验收。',
              '当前覆盖字段是同类别高斯的合成权重，不是实例分割IoU；相邻同类主体可能贡献同一像素。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__ == '__main__':
    main()
