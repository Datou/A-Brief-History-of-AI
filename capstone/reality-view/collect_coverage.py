"""Collect onboard RGB/LiDAR, re-audit, then target remaining coverage gaps.

Requires the local capture Vite server and recv-clip receiver. No training or
reference orbit images are produced. Resume skips completed clips, never rewrites.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', default='E:/reality-data/coverage-v2')
    ap.add_argument('--report', default=str(WORKSPACE / 'out/check/coverage-20261205'))
    ap.add_argument('--receiver', default='http://127.0.0.1:8778')
    ap.add_argument('--first-seed', type=int, default=10110)
    ap.add_argument('--max-clips', type=int, default=24)
    ap.add_argument('--clip-sec', type=float, default=20)
    ap.add_argument('--reserve-gb', type=float, default=3)
    ap.add_argument('--angle', default='swiftshader')
    ap.add_argument('--controlled', action='store_true', help='四种稀缺车型分时连续经过，交替同向超越/对向会车')
    ap.add_argument('--hz', type=int, choices=(5, 10), default=5, help='连续经过默认5Hz，减少慢速重复帧；复杂场景另用10Hz')
    a = ap.parse_args()
    if a.clip_sec * a.hz < 60 or a.reserve_gb < 0:
        ap.error('Need at least 60 frames per clip and nonnegative disk reserve')
    root, report = Path(a.root).resolve(), Path(a.report).resolve()
    root.mkdir(parents=True, exist_ok=True); report.mkdir(parents=True, exist_ok=True)
    audit = [sys.executable, str(HERE / 'coverage.py'), '--roots', str(root), '--out', str(report), '--stride', '2']
    subprocess.run(audit, check=True)
    log_path = report / 'collection.jsonl'
    for k in range(a.max_clips):
        data = json.loads((report / 'coverage.json').read_text(encoding='utf-8'))
        gaps = [m for m in data['models'] if m['gaps']]
        if data['models'] and not gaps:
            print('All models reach working coverage thresholds.', flush=True)
            break
        # Prioritize never-seen models, then scarce footage/angles; vehicles first.
        gaps.sort(key=lambda m: (m['kind'] != 'vehicle', m['clips'] > 0, m['object_seconds'], len(m['azimuth_bins'])))
        targets = [m for m in gaps if m['kind'] == 'vehicle'][:12] + [m for m in gaps if m['kind'] == 'building'][:8]
        plan = report / f'plan-{k:03d}.json'
        plan.write_text(json.dumps(targets), encoding='utf-8')
        seed, kind = a.first_seed + k // 2, ('city', 'town')[k % 2]
        clip = root / f'tr-{seed}-{kind}'
        if (clip / 'index.json').exists():
            continue
        free = shutil.disk_usage(root).free
        # 2 MB/frame is a conservative bound for six JPEGs + raw LiDAR.
        required = a.reserve_gb * 1024 ** 3 + a.clip_sec * a.hz * 2_000_000
        if free < required:
            print(f'Stopped before capture: {free / 1024**3:.2f} GiB free; reserve {a.reserve_gb:g} GiB.', flush=True)
            break
        command = ['node', str(WORKSPACE / 'capstone/bev-poc/run-reality.mjs'), '--clips', '--coverage',
                   f'--out={root / "tr"}', f'--seeds={seed}', f'--types={kind}',
                   f'--clipSec={a.clip_sec}', f'--hz={a.hz}', f'--recv={a.receiver}', f'--angle={a.angle}', f'--coveragePlan={plan}']
        vehicle_targets = [m for m in targets if m['kind'] == 'vehicle'][:4]
        if a.controlled and vehicle_targets:
            right = sum(sum(b in m['missing_bins'] for b in (45, 90, 135)) for m in vehicle_targets)
            left = sum(sum(b in m['missing_bins'] for b in (225, 270, 315)) for m in vehicle_targets)
            direction = 1 if right >= left else -1
            command.extend(['--controlled', f'--passDirection={direction}'])
        print(f'Collect {clip.name}: {[m["model"] for m in targets]}', flush=True)
        with (report / f'{clip.name}.log').open('w', encoding='utf-8') as log:
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=1800)
        subprocess.run(audit, check=True)
        current = json.loads((report / 'coverage.json').read_text(encoding='utf-8'))
        summary = dict(clip=str(clip), frames=len(json.loads((clip / 'index.json').read_text())['frames']) if (clip / 'index.json').exists() else 0,
                       models_seen=sum(m['object_seconds'] > 0 for m in current['models']),
                       models_ready=sum(not m['gaps'] for m in current['models']))
        with log_path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(summary) + '\n')
        print(json.dumps(summary), flush=True)
    else:
        print('Capture budget reached; see remaining gaps in REPORT.md. Coverage is not automatically sufficient.', flush=True)


if __name__ == '__main__':
    main()
