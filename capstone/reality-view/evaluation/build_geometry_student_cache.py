"""Build causal RGB/LiDAR/CAN -> geometry640 teacher pairs.

The teacher image is an offline label.  The student input contains only the
current six cameras, current LiDAR, CAN and the requested virtual-camera yaw.
"""
import argparse, json, re
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
import sys
sys.path.insert(0, str(Path(__file__).parents[1] / 'autolabel'))
from clip import Clip

ROOT = Path.home() / '.codex/data/reality-geometry640-20261227'
SETS = {
    'train': ('gaps', 'gap-', 'upper'),
    'validation': ('gaps', 'hold-', 'upper'),
    'test': ('prior', 'novel-', 'learned'),
}


def parse(name):
    m = re.match(r'(.+)-f(\d+)-yaw(-?\d+)$', name)
    if not m:
        return None
    return m.group(1), int(m.group(2)), int(m.group(3))


def resize(x, h, w, mode):
    t = torch.from_numpy(x)
    if t.ndim == 2: t = t[None, None].float()
    elif t.ndim == 3: t = t.permute(2, 0, 1)[None].float()
    out = F.interpolate(t, (h, w), mode=mode)
    return out[0] if x.ndim == 3 else out[0, 0]


def make_record(root, folder, label):
    clip_name, frame, yaw = parse(folder.name)
    log_root = root / 'logs' / clip_name
    clip = Clip(str(log_root))
    images = []
    for cam in range(6):
        image = np.asarray(Image.open(clip.image_path(frame, cam)).convert('RGB'))
        image = np.asarray(Image.fromarray(image).resize((64, 48), Image.Resampling.BILINEAR), np.float32) / 255.
        images.append(image.transpose(2, 0, 1))
    rgb = np.stack(images).astype('float32')
    raw = clip.range_image(frame).astype('float32') * (clip.lidar['range'] / 65535.)
    lidar = resize(raw / 100., 64, 256, 'bilinear').numpy().astype('float32')[None]
    can = clip.idx['frames'][frame]['can']
    can = np.asarray([can['speed'] / 20., can['yawRate']], np.float32)
    teacher = np.asarray(Image.open(folder / f'{label}.png').convert('RGB'), np.float32) / 255.
    teacher_rgb = resize(teacher, 180, 320, 'bilinear').numpy().astype('float32')
    with np.load(folder / f'{label}.npz') as data:
        depth = np.asarray(data['depth'], np.float32)
        owner = np.asarray(data['owner'], np.int64)
    teacher_depth = resize(np.clip(depth / 100., 0., 1.), 180, 320, 'bilinear').numpy().astype('float32')
    teacher_owner = resize(owner.astype('float32'), 180, 320, 'nearest').numpy().astype('int64')
    confidence = np.zeros_like(teacher_owner, np.float32)
    confidence[np.isin(teacher_owner, [1, 2, 3, 7])] = .9
    confidence[teacher_owner == 8] = .4
    confidence[teacher_owner == 0] = 0.
    return dict(rgb=torch.from_numpy(rgb), lidar=torch.from_numpy(lidar), can=torch.from_numpy(can),
                yaw=torch.tensor([np.sin(np.radians(yaw)), np.cos(np.radians(yaw))], dtype=torch.float32),
                target_rgb=torch.from_numpy(teacher_rgb),
                target_depth=torch.from_numpy(teacher_depth[None]),
                target_owner=torch.from_numpy(teacher_owner),
                confidence=torch.from_numpy(confidence),
                meta=dict(clip=clip_name, frame=frame, yaw=yaw, source=str(folder), teacher=label))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    index = dict(version='geometry640-teacher-cache-v1', train=[], validation=[], test=[])
    for split, (sub, prefix, label) in SETS.items():
        src = ROOT / sub / 'results'
        folders = [p for p in sorted(src.glob(prefix + '*')) if parse(p.name) and (p / f'{label}.png').exists()]
        for folder in folders:
            rec = make_record(ROOT / sub, folder, label)
            name = f"{rec['meta']['clip']}-f{rec['meta']['frame']}-yaw{rec['meta']['yaw']}"
            path = a.out / f'{split}-{name}.pt'
            torch.save(rec, path)
            index[split].append(dict(file=path.name, **rec['meta']))
        print(split, len(folders), flush=True)
    (a.out / 'index.json').write_text(json.dumps(index, indent=2))
    print('DONE', {k: len(v) for k, v in index.items() if k != 'version'})


if __name__ == '__main__': main()
