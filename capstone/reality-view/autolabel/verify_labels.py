"""Validate annotation completeness/schema before fitting a new teacher."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from detect import LABEL_REVISION


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root')
    ap.add_argument('--out', required=True)
    ap.add_argument('--require-complete', action='store_true')
    ap.add_argument('--label-revision', default=LABEL_REVISION, help='Explicit revision for a versioned reviewed dataset')
    a = ap.parse_args()
    result = dict(revision=a.label_revision, clips=[], missing=[], errors=[])
    for path in sorted(Path(a.root).iterdir()):
        if not path.name.startswith(('tr-', 'hw-', 'te-', 'th-')) or not (path / 'index.json').exists():
            continue
        index = json.loads((path / 'index.json').read_text(encoding='utf-8'))
        n = len(index['frames'])
        if n < 60:
            continue
        label = path / 'autolabel.json'
        if not label.exists():
            result['missing'].append(str(path)); continue
        data = json.loads(label.read_text(encoding='utf-8'))
        errors = []
        if data.get('label_revision') != a.label_revision: errors.append('old revision')
        poses = np.array(data['poses'])
        if poses.shape != (n, 3) or not np.isfinite(poses).all(): errors.append('invalid poses')
        if len(data['detections']) != n: errors.append('incomplete detections')
        ids = [t['id'] for t in data['tracks']]
        if len(set(ids)) != len(ids): errors.append('duplicate track IDs')
        for t in data['tracks']:
            frames = t['frames']
            if not frames or frames != list(range(frames[0], frames[-1] + 1)) or frames[0] < 0 or frames[-1] >= n:
                errors.append(f'bad frames {t["id"]}'); continue
            values = [t[k] for k in ('x', 'y', 'yaw', 'speed')]
            if any(len(v) != len(frames) for v in values) or not np.isfinite(np.array(values)).all():
                errors.append(f'bad trajectory {t["id"]}')
            if t['cls'] not in ('vehicle', 'motorcycle', 'pedestrian'):
                errors.append(f'bad class {t["id"]}')
            if not all(np.isfinite(t[k]) and t[k] > 0 for k in ('l', 'w', 'h')):
                errors.append(f'bad dimensions {t["id"]}')
            if len(t.get('observed_frames', [])) != t['nobs']:
                errors.append(f'bad observation count {t["id"]}')
            supported = t.get('point_supported_frames', [])
            if len(set(supported)) != len(supported) or not set(supported) <= set(frames) or set(supported) & set(t['observed_frames']):
                errors.append(f'bad supported completion frames {t["id"]}')
            if not set(t.get('weak_geometry_frames', [])) <= set(t['observed_frames']):
                errors.append(f'bad weak geometry frames {t["id"]}')
        result['clips'].append(dict(clip=str(path), frames=n,
                                    classes=dict(Counter(t['cls'] for t in data['tracks'])),
                                    moving=dict(Counter(t['cls'] for t in data['tracks'] if t['moving'])),
                                    seconds=data['seconds']))
        if errors: result['errors'].append(dict(clip=str(path), errors=errors))
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(dict(complete=len(result['clips']), pending=len(result['missing']), errors=len(result['errors']))))
    if result['errors'] or (a.require_complete and result['missing']):
        raise SystemExit(1)


if __name__ == '__main__': main()
