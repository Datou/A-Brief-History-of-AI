"""Extend frozen evaluation replays with the two observed times. No training exports."""
import argparse
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHECK = HERE.parents[2] / 'out/check'
BASE = CHECK / 'reality-3d-truth-20261211'
OUT = CHECK / 'reality-oracle-20261213'
CLIPS = ('tr-queue-10300-city', 'te-9506-town')


def capture(clip, port):
    plan = json.loads((BASE / (clip+'-f5') / 'replay-plan.json').read_text())
    plan.setdefault('policy', None)
    assert plan['evaluation_only'] and plan['anchor']==5 and plan['holdout']==5
    source = Path('E:/reality-data') / ('coverage-v2' if plan['policy'] else 'clips-v1') / clip
    if plan['policy']:
        coverage = json.loads((source/'_coverage.json').read_text())['frames']
        audit = [dict(idx=f['idx'], t=f['t'], ego=f['ego'], pedestrians=None,
                      traffic=[dict(v,type=v['cls']) for v in f['vehicles']]) for f in coverage]
    else:
        audit = json.loads((source/'_audit_labels.json').read_text(encoding='utf8'))['frames']
    assert audit[5] == plan['frames'][0]['previous_audit']
    # The extra chase renders at 4/5 are discarded. Only source passes are used.
    prefix = [dict(frame=i,t=audit[i]['t'],audit=audit[i],previous_audit=audit[i-1],
                   c2world0=plan['frames'][0]['c2world0']) for i in (4,5)]
    plan.update(trace_source_labels=True,trace_instances=True,frames=prefix+plan['frames'])
    dest = OUT/clip
    dest.mkdir(parents=True,exist_ok=True)
    path = dest/'plan.json'
    path.write_text(json.dumps(plan),encoding='utf-8')
    subprocess.run(['node',str(HERE/'render_reference.mjs'),f'--port={port}',
                    f'--plan={path}',f'--out={dest}'],check=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=5189)
    args=ap.parse_args()
    for clip in CLIPS:
        capture(clip, args.port)
