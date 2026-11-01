# diag-extrapolation.py — 把"hallucination_rate"从误导性指标变成可解释的量。
# masked 格的 GT 是"无证据"而不是"空"，所以"在那里预测了东西"本身不算错：
# 建筑内部被墙挡住 -> 无回波 -> masked，而那里物理上确实是建筑。
# 这里量的是：模型在 masked 域预测 structure 的位置，离最近的可观测 structure 有多远。
# 如果绝大多数就在墙内侧几个格内，那叫"合理的向内推断"，不叫幻觉。
import numpy as np
from scipy import ndimage
from bev_common import CLS_NAMES, N, load_shard, load_labels
idx, mm = load_shard("data/test-traffic")
nch, az = idx["lidar"]["channels"], idx["lidar"]["azimuths"]
# 用 checkpoint 里的预测不方便，这里直接复用 eval 的产物太麻烦 —— 改为在线重算：
import torch
from bev_common import direction_table, frame_points, pillarize, BEVNet
ck = torch.load("model/bev.pt", map_location="cpu", weights_only=False)
lidar = ck["lidar"]; tab = direction_table(lidar)
m = BEVNet(len(CLS_NAMES)).eval(); m.load_state_dict(ck["state"])
hist = []
tot_struct_masked = 0
for meta in idx["frames"][:12]:
    lab, pas = load_labels(mm, meta["off"], nch, az)
    pts = frame_points(mm, meta, tab, lidar, nch, az)
    c, f, mk = pillarize(pts)
    with torch.no_grad():
        pr = m([c], [f], [mk], torch.from_numpy(pas.astype(np.float32) / 8.0)[None, None]).argmax(1)[0].numpy()
    obs_struct = lab == 4
    if not obs_struct.any():
        continue
    # 到最近可观测 structure 的距离（格）
    dist = ndimage.distance_transform_edt(~obs_struct)
    pred_struct_masked = (pr == 4) & (lab == 0)
    tot_struct_masked += int(pred_struct_masked.sum())
    if pred_struct_masked.any():
        hist.append(dist[pred_struct_masked])
if hist:
    d = np.concatenate(hist)
    print(f"masked 域预测为 structure 的格: {tot_struct_masked}")
    for thr in (1, 2, 4, 8, 16):
        print(f"  离最近可观测墙 <= {thr:2d} 格: {100*(d<=thr).mean():6.1f}%")
    print(f"  距离中位数 {np.median(d):.1f} 格 = {np.median(d)*0.25:.1f} m, 90 分位 {np.percentile(d,90):.1f} 格")