"""Finish paired ANNA study: frozen test, full inventory and endpoint checks.

Validation selects best.pt; test scores never change weights or selection.
Upstream inventory sidecars are read only by the separate evaluation program.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import torch

from data import atomic_save, fingerprint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--experiment', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    experiment, out = Path(args.experiment), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    contract = json.loads((experiment / 'experiment.json').read_text(encoding='utf-8'))
    names = ['none' if s == 0 else f'anna-{s:g}' for s in contract['strengths']]
    selections = {}
    for name in names:
        run = experiment / name
        latest = torch.load(run / 'latest.pt', map_location='cpu', weights_only=False)
        ck = torch.load(run / 'best.pt', map_location='cpu', weights_only=False)
        if latest['experiment_step'] != contract['steps'] or latest['experiment'] != contract:
            raise ValueError('Training incomplete or experiment contract changed')
        selections[name] = dict(step=ck['experiment_step'], validation=ck['validation'],
                                hash=fingerprint(run / 'best.pt'), endpoint_hash=fingerprint(run / 'latest.pt'))
    selected = min(names, key=lambda n: selections[n]['validation']['loss'])
    selection = dict(arms=selections, validation_selected=selected,
                     note='Declared before test evaluation. Endpoints are diagnostics, not test-selected checkpoints.')
    selection_path = out / 'validation-selection.json'
    if selection_path.exists() and json.loads(selection_path.read_text(encoding='utf-8')) != selection:
        raise ValueError('Selected checkpoints changed; use a new output directory')
    selection_path.write_text(json.dumps(selection, indent=2), encoding='utf-8')
    env = dict(os.environ, PYTHONUTF8='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    base = Path(__file__).resolve().parent

    def execute(script, arguments, directory):
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / (script + '.log')).open('w', encoding='utf-8') as stream:
            subprocess.run([sys.executable, '-u', str(base / script), *arguments], check=True,
                           env=env, stdout=stream, stderr=subprocess.STDOUT)
        print('DONE', directory, script, flush=True)

    for name in names:
        run = experiment / name
        for checkpoint, label in [('best.pt', 'selected-test'), ('latest.pt', 'endpoint-test')]:
            directory = out / name / label
            execute('eval.py', ['--run', str(run), '--checkpoint', checkpoint,
                               '--split', 'test', '--out', str(directory)], directory)
        directory = out / name / 'fleet'
        execute('audit_actors.py', ['--run', str(run), '--out', str(directory)], directory)
    summary = dict(selection=selection, arms={})
    for name in names:
        summary['arms'][name] = {}
        for label in ('selected-test', 'endpoint-test'):
            metrics = json.loads((out / name / label / 'metrics.json').read_text(encoding='utf-8'))
            summary['arms'][name][label] = dict(step=metrics['step'], shared=metrics['shared'])
        fleet = json.loads((out / name / 'fleet/audit.json').read_text(encoding='utf-8'))
        baseline = json.loads((out / 'none/fleet/audit.json').read_text(encoding='utf-8'))
        key = lambda c: (c['clip'], c['frame'], c.get('near', False), c['id'], c['cam'])
        lookup = {key(c): c for c in baseline['cases']}
        if {key(c) for c in fleet['cases']} != set(lookup):
            raise ValueError('Inventory observation keys differ across paired arms')
        pairs = [dict(c, delta=c['psnr'] - lookup[key(c)]['psnr'],
                      coverage_delta=c['coverage'] - lookup[key(c)]['coverage']) for c in fleet['cases']]
        (out / name / 'fleet/paired-vs-none.json').write_text(json.dumps(pairs, indent=2), encoding='utf-8')
        summary['arms'][name]['inventory_subjects'] = len(fleet['models'])
        summary['arms'][name]['test_observations'] = {
            cls: dict(n=len(rows), improved=sum(r['delta'] > .1 for r in rows),
                      worsened=sum(r['delta'] < -.1 for r in rows),
                      coverage_drop_gt_1pct=sum(r['coverage_delta'] < -.01 for r in rows))
            for cls in ('vehicle', 'motorcycle', 'pedestrian')
            for rows in [[r for r in pairs if r['split'] == 'test' and r['cls'] == cls]]}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('ANNA STUDY EVALUATION COMPLETE', flush=True)


if __name__ == '__main__':
    main()
