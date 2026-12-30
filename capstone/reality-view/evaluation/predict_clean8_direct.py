"""Eight future frames from a sensor prefix. No simulator or truth cache required."""
import argparse
import json
from pathlib import Path

from PIL import Image
import torch

from build_clean8_cache import CausalClip, LOGS, load_reconstructor, query_condition
from clean8_gate import Correction
from fsd_views import orbit_camera


@torch.no_grad()
def predict(clip, anchor, yaw, weights, out, limit=False):
    model, step = load_reconstructor()
    stream = CausalClip(LOGS / clip)
    cond, dt = query_condition(model, stream, anchor, yaw)
    configs = [json.loads(path.with_suffix('.json').read_text()) for path in weights]
    memory = configs[0].get('memory', False)
    if any(cfg['mode'] != 'direct' or cfg.get('memory', False) != memory for cfg in configs):
        raise ValueError('Use matching direct head configurations')
    if limit and not memory:
        raise ValueError('Projection limit requires memory weights')
    if memory:
        from clean8_memory import render_views
        _, cond['memory'] = next(render_views(model, stream, anchor, [yaw], limit=limit))
    net = Correction('direct', memory=memory).cuda().eval()
    predictions = []
    for path in weights:
        net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        predictions.append(net(cond))
    mean = torch.stack(predictions).mean(0)
    out.mkdir(parents=True, exist_ok=True)
    outputs = {'coarse': cond['coarse'], 'corrected': mean}
    if memory:
        outputs['memory'] = cond['memory'][:, :, :3]
    for name, batch in outputs.items():
        for offset, frame in enumerate(batch[0], 1):
            rgb = (frame.permute(1, 2, 0).clamp(0, 1) * 255).round().byte().cpu().numpy()
            Image.fromarray(rgb).save(out / f'{name}-{anchor + offset:05d}.png')
    meta = dict(clip=clip, anchor=anchor, dt=dt, camera=orbit_camera(yaw)[2],
                resolution=list(mean.shape[-2:]), scene_step=step, weights=list(map(str, weights)),
                memory=memory, limited=limit, ego_overlay=False, visibility_audited=False)
    (out / 'prediction.json').write_text(json.dumps(meta, indent=2))
    return mean


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--clip', required=True)
    ap.add_argument('--anchor', type=int, required=True)
    ap.add_argument('--yaw', type=float, default=0)
    ap.add_argument('--weights', type=Path, nargs='+', required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--limit', action='store_true')
    args = ap.parse_args()
    torch.set_num_threads(4)
    predict(args.clip, args.anchor, args.yaw, args.weights, args.out, args.limit)
