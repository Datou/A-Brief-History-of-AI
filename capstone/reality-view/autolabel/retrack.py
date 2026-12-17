"""Read-only pose reuse for tracking A/B; candidates cannot replace canonical labels.

Only reads sensor-derived poses/detections. No acquisition/reference metadata.
After accepting an algorithm change, run.py must recompute masked odometry too.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from clip import Clip
from completion import extend_supported
from track import build_tracks


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    root, out = Path(a.root).resolve(), Path(a.out).resolve()
    if out == root or root in out.parents:
        ap.error('Candidates must be outside the sensor dataset')
    for path in sorted(root.iterdir()):
        if not path.name.startswith(('tr-', 'te-', 'hw-', 'th-')) or not (path / 'autolabel.json').exists():
            continue
        data = json.loads((path / 'autolabel.json').read_text(encoding='utf-8'))
        idx = json.loads((path / 'index.json').read_text(encoding='utf-8'))
        dets = json.loads((path / 'autolabel_detections.json').read_text(encoding='utf-8'))['detections']
        poses = np.array(data['poses'])
        data['tracks'] = build_tracks(dets, poses, 1 / idx['hz'], idx['lidar']['mountAhead'])
        data['tracks'] = extend_supported(data['tracks'], Clip(str(path)), poses)
        data['label_revision'] = 'candidate-reused-poses'
        dest = out / path.name
        dest.mkdir(parents=True, exist_ok=True)
        (dest / 'autolabel.json').write_text(json.dumps(data), encoding='utf-8')
        print(path.name, len(data['tracks']), flush=True)


if __name__ == '__main__': main()
