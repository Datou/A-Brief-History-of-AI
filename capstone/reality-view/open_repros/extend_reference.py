"""Evaluation ONLY: replay a warmed-up query, after reconstruction has finished."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

root=Path(sys.argv[1]);old=Path('D:/brilliant/out/check/reality-3d-truth-20261211')
for short,clip,original in [('town','te-9506-town','clips-v1'),('queue','tr-queue-10300-city','coverage-v2')]:
    prediction=root/f'results/orv-{short}-quality/gaussians-00069.npz'
    z=np.load(prediction) # frozen prediction/query exist BEFORE audit access
    plan=json.loads((old/f'{clip}-f5/replay-plan.json').read_text())
    source=Path(plan['source_dir']);auditroot=Path('E:/reality-data')/original/clip
    index=json.loads((source/'index.json').read_text());assert index==json.loads((auditroot/'index.json').read_text())
    if (auditroot/'_audit_labels.json').exists():audit=json.loads((auditroot/'_audit_labels.json').read_text(encoding='utf8'))['frames']
    else:
        coverage=json.loads((auditroot/'_coverage.json').read_text())
        audit=[dict(idx=f['idx'],t=f['t'],ego=f['ego'],traffic=[dict(v,type=v['cls']) for v in f['vehicles']],pedestrians=None) for f in coverage['frames']]
    f=69
    for k in range(6):
        p=index['frames'][f]['imgs'][k]
        assert hashlib.sha256((source/p).read_bytes()).digest()==hashlib.sha256((auditroot/p).read_bytes()).digest()
    plan.update(frames=[dict(frame=f,t=index['frames'][f]['t'],seconds=0.,c2world0=np.linalg.inv(z['T_cw']).tolist(),
        audit=audit[f],previous_audit=audit[f-1])],anchor=f,models=[],camera_policy='current CAN-only causal pose; camera from frozen ORV query')
    out=root/f'results/truth-{short}-warm';out.mkdir(parents=True,exist_ok=True)
    (out/'replay-plan.json').write_text(json.dumps(plan,indent=2))
    print(out)
