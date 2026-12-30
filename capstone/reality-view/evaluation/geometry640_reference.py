"""Evaluation-only simulator replay for current-time, ego-relative cameras."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from geometry640_sensors import CASES, LOGS, WORK, orbit_camera
from orbit_visibility_audit import visibility


def ego(e):
    c, s = np.cos(e['heading']), np.sin(e['heading'])
    return np.array([[c, s, 0, e['x']], [0, 0, 1, 0], [s, -c, 0, e['z']], [0, 0, 0, 1]])


def replay(name, yaw, folder, port):
    idx = json.loads((LOGS / name / 'index.json').read_text())
    cov = json.loads((Path('E:/reality-data/coverage-v2') / name / '_coverage.json').read_text())
    frames = [dict(idx=f['idx'], t=f['t'], ego=f['ego'], pedestrians=None,
                   traffic=[dict(v, type=v['cls']) for v in f['vehicles']]) for f in cov['frames']]
    P, K, spec = orbit_camera(yaw)
    items = []
    for t in CASES[name]:
        assert frames[t]['idx'] == t and idx['frames'][t]['t'] == frames[t]['t']
        query = np.linalg.inv(ego(frames[0]['ego'])) @ ego(frames[t]['ego']) @ P
        items.append(dict(frame=t, t=frames[t]['t'], audit=frames[t], previous_audit=frames[t-1],
                          c2world0=query.tolist()))
    plan = dict(evaluation_only=True, trace_source_labels=True, trace_instances=True, clip=name,
                policy=cov['catalog']['policy'], seed=idx['seed'], type=idx['type'], clipSec=idx['clipSec'],
                initial_ego=frames[0]['ego'], ego_samples=[a['ego'] for a in frames], hz=idx['hz'],
                first_t=frames[0]['t'], width=640, height=360, K=K.tolist(), camera=spec, frames=items,
                calib=idx['calib'] if yaw == 0 else [])
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'plan.json'
    path.write_text(json.dumps(plan))
    subprocess.run(['node', str(Path(__file__).with_name('render_ego_probe.mjs')),
                    f'--port={port}', f'--plan={path}', f'--out={folder}'], check=True,
                   stdout=subprocess.DEVNULL)
    checks = json.loads((folder / 'render-checks.json').read_text())['checks']
    assert [c['frame'] for c in checks] == list(CASES[name])
    assert all(max(c['pose_max_error'], c['intrinsic_max_error']) < 1e-5 for c in checks)
    return [dict(clip=name, yaw=yaw, **visibility(folder, folder, f'{t:05d}')) for t in CASES[name]]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', type=Path, default=WORK)
    ap.add_argument('--port', type=int, default=5189)
    args = ap.parse_args()
    results = []
    for yaw in (0, -45, 120):
        for name in CASES:
            rows = replay(name, yaw, args.work / 'reference' / name / str(yaw), args.port)
            print(name, yaw, [r['occluded'] for r in rows], flush=True)
            results.extend(rows)
    (args.work / 'reference/visibility.json').write_text(json.dumps(results, indent=2))
