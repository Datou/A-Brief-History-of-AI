# inspect-data.py — 数据集体检：不只是类别格数，还要数**实例数**。
# 原因：格级占比会骗人。一辆车 1.9x4.16m = 32 格，占可观测域 0.1%，但"检测到一辆车"这件事
# 是一个实例级事件。评测车辆级 P/R/F1 需要知道测试集里到底有多少个 GT 车辆实例。
import json, os, sys
import numpy as np
from scipy import ndimage

N = 256
CLS = ["masked", "free", "vehicle", "pedestrian", "structure", "vegetation"]

def report(d):
    p = os.path.join(d, "index.json")
    if not os.path.exists(p): print(f"{d}: 不存在"); return None
    idx = json.load(open(p))
    lidar = idx["lidar"]; nch, az = lidar["channels"], lidar["azimuths"]
    fb = nch * az * 2 + N * N + N * N
    mm = np.memmap(os.path.join(d, "frames.bin"), dtype=np.uint8, mode="r")
    frames = idx["frames"]
    cells = np.zeros(6, np.int64)
    veh_inst, ped_inst, obs_frac = [], [], []
    for m in frames:
        a = m["off"] + nch * az * 2
        lab = np.frombuffer(mm[a:a + N * N].tobytes(), dtype=np.uint8).reshape(N, N)
        cells += np.bincount(lab.ravel(), minlength=6)
        obs_frac.append((lab > 0).mean())
        for c, acc in ((2, veh_inst), (3, ped_inst)):
            l, n = ndimage.label(lab == c)
            if n:
                sizes = np.bincount(l.ravel())[1:]
                acc.append(int((sizes >= 6).sum()))
    obs = cells[1:].sum()
    print(f"\n=== {d} ===  {len(frames)} 帧  {mm.shape[0]/1048576:.0f} MB  可观测格 {100*obs/cells.sum():.1f}%")
    print("  格数占比(全部格):", "  ".join(f"{CLS[i]} {100*cells[i]/cells.sum():.3f}%" for i in range(6)))
    print("  格数占比(可观测):", "  ".join(f"{CLS[i]} {100*cells[i]/obs:.3f}%" for i in range(1, 6)))
    print(f"  含车辆的帧 {sum(1 for v in veh_inst if v)}/{len(frames)}  车辆实例总数 {sum(veh_inst)}  每帧中位数 {np.median(veh_inst):.0f}")
    print(f"  含行人的帧 {sum(1 for v in ped_inst if v)}/{len(frames)}  行人实例总数 {sum(ped_inst)}")
    return dict(frames=len(frames), cells=cells.tolist(), veh_inst=sum(veh_inst), ped_inst=sum(ped_inst))

if __name__ == "__main__":
    for d in (sys.argv[1:] or ["data/train", "data/train2", "data/val", "data/test", "data/test-traffic"]):
        report(d)