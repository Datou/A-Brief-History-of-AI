import sys, math, json, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
sys.path.insert(0, r"D:\brilliant\capstone\reality-view\evaluation")
import drivingforward_probe as D

def lookat(pos, look, width, height, hfov_deg):
    pos = np.asarray(pos, float); look = np.asarray(look, float)
    forward = look - pos; forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 0., 1.]); right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    c2e = np.eye(4, dtype=np.float32)
    c2e[:3, :3] = np.stack([right, down, forward], axis=1)
    c2e[:3, 3] = pos
    fx = width / 2 / math.tan(math.radians(hfov_deg) / 2)
    K = np.array([[fx, 0, width / 2], [0, fx, height / 2], [0, 0, 1]], np.float32)
    return c2e, K

out = D.OUT / "view-sweep"
out.mkdir(parents=True, exist_ok=True)
model = D.DrivingForwardSF("cuda")
inp = model.load_inputs(D.LOGS / "tr-10207-city", 24)
fields = model.predict(inp)
print(model.report, flush=True)
for height, pitch_deg in [(2.4, 8.0), (4.5, 8.0), (6.5, 12.0), (9.94, 22.1)]:
    pitch = math.radians(pitch_deg)
    pos = np.array([0., -7.5, height])
    axis = np.array([0., math.cos(pitch), -math.sin(pitch)])
    c2e, K = lookat(pos, pos + axis, 640, 360, 60.0)
    with torch.inference_mode():
        rgb = model.render_chase(fields, dict(c2e=c2e, K=K), 640, 360, bg=(0., 0., 0.))
        target_nusc = D.to_nusc_transform(c2e)
        cleaned = model.clean_fields(fields, target_nusc)
        rgbc = model.render_chase(cleaned, dict(c2e=c2e, K=K), 640, 360, bg=(0., 0., 0.))
    D.save_tensor(out / f"mrv-back7.5-up{height:g}-pitch{pitch_deg:g}.png", rgb)
    D.save_tensor(out / f"mrv-back7.5-up{height:g}-pitch{pitch_deg:g}-clean.png", rgbc)
    print("rendered", height, pitch_deg, model.report.get("clean_stats"), flush=True)
torch.cuda.empty_cache()
