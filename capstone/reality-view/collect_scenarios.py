"""Capture dense queues/roundabouts with disjoint train/evaluation seeds."""
import json
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
ROOT = Path('E:/reality-data/coverage-v2')
REPORT = WORKSPACE / 'out/check/coverage-20261205'
JOBS = [('tr-', 'queue', 10300, 'city'), ('tr-', 'queue', 10301, 'town'),
        ('te-', 'queue', 11300, 'city'), ('tr-', 'roundabout', 10310, 'city'),
        ('tr-', 'roundabout', 10312, 'city'), ('te-', 'roundabout', 11310, 'city')]


def main():
    summaries = []
    for split, scenario, seed, kind in JOBS:
        stem = split + scenario
        clip = ROOT / f'{stem}-{seed}-{kind}'
        if not (clip / 'index.json').exists():
            if shutil.disk_usage(ROOT).free < 3.6 * 1024**3:
                raise RuntimeError('Insufficient space for another scenario; preserve 3 GiB')
            command = ['node', str(WORKSPACE / 'capstone/bev-poc/run-reality.mjs'), '--clips', '--coverage',
                       f'--scenario={scenario}', '--angle=swiftshader', f'--out={ROOT / stem}',
                       f'--seeds={seed}', f'--types={kind}', '--clipSec=24', '--recv=http://127.0.0.1:8778']
            print('Capturing', clip.name, flush=True)
            with (REPORT / (clip.name + '.log')).open('w', encoding='utf-8') as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1800)
        idx = json.loads((clip / 'index.json').read_text())
        cov = json.loads((clip / '_coverage.json').read_text())
        if idx.get('crashed') or len(idx['frames']) < 240:
            raise RuntimeError(f'Scenario truncated: {clip}: {idx.get("crashed")}')
        if len(cov['frames']) != len(idx['frames']) or not all(f['gpu'] for f in cov['frames']):
            raise RuntimeError(f'Invalid/missing mesh LiDAR: {clip}')
        summary = dict(clip=str(clip), split='train' if split == 'tr-' else 'evaluation',
                       seed=seed, frames=len(idx['frames']), seconds=len(idx['frames']) / idx['hz'],
                       policy=cov['catalog']['policy'])
        summaries.append(summary)
        (REPORT / 'scenarios.json').write_text(json.dumps(summaries, indent=2), encoding='utf-8')
        print('Validated', clip.name, summary['frames'], flush=True)


if __name__ == '__main__': main()
