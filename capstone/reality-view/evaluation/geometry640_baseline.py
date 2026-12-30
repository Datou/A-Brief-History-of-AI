"""Render the frozen Gaussian reconstruction for the same external camera at t."""
from PIL import Image
import torch
from geometry640_sensors import CASES, WORK, make_stream, orbit_camera
from build_clean8_cache import load_reconstructor, prepare, device
from model import render


@torch.no_grad()
def main():
    model, step = load_reconstructor()
    print('Frozen step', step, flush=True)
    for name, frames in CASES.items():
        for t in frames:
            stream = make_stream(name, t)
            cpu, meta = prepare(stream, t, None, external_view=True)
            assert len(meta['source_inputs']) == 12
            data = device(cpu)
            base, _ = model(data)
            for yaw in (0, -45, 120):
                P, K, _ = orbit_camera(yaw)
                cam = data['transform'][1] @ torch.as_tensor(P, dtype=torch.float32, device='cuda')
                query = dict(data, K=torch.as_tensor(K, dtype=torch.float32, device='cuda'),
                             width=640, height=360)
                color = render(base, query, dict(view=cam.inverse()))[0]
                folder = WORK / 'results' / f'{name}-f{t}-yaw{yaw}'
                folder.mkdir(parents=True, exist_ok=True)
                img = (color.clamp(0, 1)*255).round().byte().cpu().numpy()
                Image.fromarray(img).save(folder / 'baseline.png')
            print(name, t, flush=True)


if __name__ == '__main__':
    main()
