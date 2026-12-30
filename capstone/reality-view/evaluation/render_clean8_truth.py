"""Render eight future frames of FINAL FSD-view truth for the 8-frame proxy.

The camera is fsd_chase_fit_v2; camera world poses are the same causal CAN
extrapolation used by the generator (never actual future ego poses).  Ground
truth RGB is simulator truth WITHOUT our ego; no ego asset/pasted mask enters
training or L1.  Only replay-compatible controlled-pass clips are used here.

Usage (server: node vite.js --port 5189 in _audit/jev):
  python render_clean8_truth.py --set train --out out/check/reality-video8-proxy-20261218/truth
"""
import argparse, json, subprocess, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parents[2]
RV = ROOT / 'capstone/reality-view'
sys.path.insert(0, str(RV / 'unified'))
from causal_data import CausalClip, prepare
from causal_video import future_transforms
from fsd_views import orbit_camera

LOGS = Path('E:/reality-data/rgb-reviewed-20261207')
COVERAGE = Path('E:/reality-data/coverage-v2')

# Held-out default-view anchors from the validation split plus new training clips.
SETS = {
    'train': [('tr-10205-town', [15, 40, 66, 88]), ('tr-10206-city', [15, 40, 66, 88]),
              ('tr-10207-town', [15, 40, 66, 88]), ('tr-10208-city', [15, 40, 66, 88]),
              ('tr-10208-town', [15, 40, 66, 88]), ('tr-10209-city', [15, 40, 66, 88]),
              ('tr-10209-town', [15, 40, 66, 88])],
    'validation': [('tr-10207-city', [24, 75]), ('tr-10206-town', [17, 75])],
}


def make_plan(clip, anchor, stream, frames=8, yaw=0):
    c2e, K, spec = orbit_camera(yaw)
    idx = json.loads((LOGS / clip / 'index.json').read_text())
    cov = json.loads((COVERAGE / clip / '_coverage.json').read_text())
    policy = cov['catalog'].get('policy')
    assert policy and policy['mode'] == 'controlled-pass', (clip, policy)
    audit = [dict(idx=f['idx'], t=f['t'], ego=f['ego'],
                  traffic=[dict(v, type=v['cls']) for v in f['vehicles']], pedestrians=None)
             for f in cov['frames']]
    for t in range(anchor + 1, anchor + frames + 1):
        assert audit[t]['idx'] == t and abs(idx['frames'][t]['t'] - audit[t]['t']) < 1e-9
    cpu, _ = prepare(stream, anchor, anchor % 6)
    out = []
    for t in range(anchor + 1, anchor + frames + 1):
        ego, _transforms = future_transforms(cpu, (t - anchor) * cpu['dt'])
        out.append(dict(frame=t, t=audit[t]['t'], audit=audit[t], previous_audit=audit[t - 1],
                        c2world0=(ego @ __import__('torch').as_tensor(c2e, dtype=ego.dtype)).tolist()))
    return dict(evaluation_only=True, trace_source_labels=True, trace_instances=True, clip=clip,
                source_dir=str(LOGS / clip), policy=policy, seed=idx['seed'], type=idx['type'],
                clipSec=idx['clipSec'], hz=idx['hz'], initial_ego=audit[0]['ego'], first_t=audit[0]['t'],
                calib=idx['calib'], ego_samples=[a['ego'] for a in audit[:anchor + frames + 1]],
                width=640, height=360, anchor=anchor, holdout=anchor % 6, K=K.tolist(), camera=spec,
                target_view=f"{spec['preset']} yaw={yaw}; no own-ego, no future-ego leakage",
                frames=out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', choices=list(SETS), default='train')
    ap.add_argument('--out', required=True)
    ap.add_argument('--port', type=int, default=5189)
    ap.add_argument('--reuse', action='store_true')
    ap.add_argument('--cases', default=None, help='optional clip:anchor,... subset for a smoke test')
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cases = SETS[a.set]
    if a.cases:
        wanted = {p.split(':')[0]: [int(x) for x in p.split(':')[1].split(',')] for p in a.cases.split(';')}
        cases = [(c, wanted[c]) for c in wanted]
    streams = {}
    for clip, anchors in cases:
        if clip not in streams:
            streams[clip] = CausalClip(LOGS / clip)
        stream = streams[clip]
        for anchor in anchors:
            d = out / f'{clip}-f{anchor}'; d.mkdir(parents=True, exist_ok=True)
            plan = make_plan(clip, anchor, stream)
            (d / 'plan.json').write_text(json.dumps(plan))
            if a.reuse and (d / 'render-checks.json').exists():
                continue
            print('RENDER', clip, anchor, flush=True)
            subprocess.run(['node', str(RV / 'evaluation/render_reference.mjs'), f'--port={a.port}',
                            f'--out={d}', f'--plan={d / "plan.json"}'], check=True)
            checks = json.loads((d / 'render-checks.json').read_text())['checks']
            assert len(checks) == 8 and max(max(c['pose_max_error'], c['intrinsic_max_error']) for c in checks) < 1e-5
    print('DONE', out, flush=True)


if __name__ == '__main__':
    main()
