# check-passage.py — 服务端 GPU 版 passage 与 **真 JS**（check-passage.mjs 导出）逐格对拍。
#
# 准入门槛（父代理定的）：差异格数 / 65536、最大差值、差异格分布特征；判据 差异 ≤1 且占比 ≤0.1%，
# 逐格完全相同更好。同时把分片里落盘的 passage 也拉进来做三方对照（那才是模型训练吃的输入）。
#
# 用法：
#   node check-passage.mjs data/v4/te-9401-city 6          # 先生成参考
#   python check-passage.py --ref _smoke/passage-ref       # 再对拍
import argparse, json, os, statistics, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bev_common import (N, load_shard, direction_table, passage_torch, passage_js_points,
                        occupancy_evidence, frame_range)

RANGE_BYTES, PAS_BYTES = 128 * 1024 * 2, N * N


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="_smoke/passage-ref")
    ap.add_argument("--frames", type=int, default=0, help="0 = 全部")
    ap.add_argument("--reps", type=int, default=5, help="GPU 计时重复次数")
    ap.add_argument("--http", action="store_true", help="额外起服务，逐字节比对 客户端 passage vs 服务端 passage")
    ap.add_argument("--ckpt", default="model/bev10.pt")
    ap.add_argument("--port", type=int, default=8899)
    a = ap.parse_args()
    ref_dir = a.ref if os.path.isabs(a.ref) else os.path.join(HERE, a.ref)
    meta = json.load(open(os.path.join(ref_dir, "index.json"), encoding="utf-8"))
    shard = meta["dir"] if os.path.isabs(meta["dir"]) else os.path.join(HERE, meta["dir"])
    idx, mm = load_shard(shard)
    nch, az = idx["lidar"]["channels"], idx["lidar"]["azimuths"]
    n = min(a.frames or meta["n"], meta["n"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"参考 {ref_dir}（{n} 帧，来自 {os.path.basename(shard)}）| 设备 {dev}")

    tot_cells = tot_diff = 0
    worst = (0, 0)
    diff_hist = {}
    t_gpu, t_jsref = [], []
    for f in range(n):
        m = idx["frames"][f]
        off = m["off"]
        rng = np.frombuffer(mm[off:off + RANGE_BYTES].tobytes(), dtype=np.uint16).reshape(nch, az)
        recorded = np.frombuffer(mm[off + RANGE_BYTES + PAS_BYTES: off + RANGE_BYTES + 2 * PAS_BYTES].tobytes(),
                                 dtype=np.uint8).reshape(N, N)
        ref = np.fromfile(os.path.join(ref_dir, f"pass-{f:03d}.bin"), dtype=np.uint8).reshape(N, N)
        rec = np.fromfile(os.path.join(ref_dir, f"rec-{f:03d}.bin"), dtype=np.uint8).reshape(N, N)
        assert np.array_equal(rec, recorded), "参考里的落盘 passage 与分片不一致（参考过期了？）"

        rng_t = torch.from_numpy(np.ascontiguousarray(rng)).to(dev)
        t0 = time.perf_counter()                       # 第一次含 kernel 编译
        gpu = passage_torch(rng_t, idx["lidar"]).cpu().numpy()
        torch.cuda.synchronize()
        t_first = (time.perf_counter() - t0) * 1e3
        ts = []
        for _ in range(a.reps):
            t0 = time.perf_counter()
            passage_torch(rng_t, idx["lidar"])
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1e3)
        t_gpu.append(statistics.median(ts))
        ev = occupancy_evidence(rng, direction_table(idx["lidar"]), idx["lidar"])

        d = np.abs(gpu.astype(np.int32) - ref.astype(np.int32))
        nd = int((d > 0).sum())
        tot_cells += d.size; tot_diff += nd
        worst = max(worst, (int(d.max()), f))
        for v, c in zip(*np.unique(d[d > 0], return_counts=True)):
            diff_hist[int(v)] = diff_hist.get(int(v), 0) + int(c)
        # 差异格分布特征：是否落在掠射边界 / 饱和格 / 射线没扫到的格
        if nd:
            dd = np.argwhere(d > 0)
            in_ev = float(ev[dd[:, 0], dd[:, 1]].mean())
            sat = float(((ref[dd[:, 0], dd[:, 1]] >= 254) | (gpu[dd[:, 0], dd[:, 1]] >= 254)).mean())
            print(f"  帧{f}: 差异 {nd} 格 | max|Δ| {int(d.max())} | 其中在射线扫过域内 {100*in_ev:.1f}%"
                  f" | 涉及饱和格 {100*sat:.1f}%")
        else:
            print(f"  帧{f}: **逐格完全相同**（sum={int(gpu.sum())} vs JS {int(ref.sum())}）"
                  f" | GPU {t_first:.1f} ms（首次）/ {statistics.median(ts):.2f} ms（稳态，含同步）")

    print(f"\n=== GPU passage vs JS encodePassage（{n} 帧）===")
    print(f"  总格数 {tot_cells}，差异格 {tot_diff}（{100*tot_diff/tot_cells:.4f}%）"
          f" | 最大差值 {worst[0]}（帧{worst[1]}）")
    if diff_hist:
        print(f"  差值分布: {dict(sorted(diff_hist.items())[:8])}")
    print(f"  GPU 稳态耗时 中位数 {statistics.median(t_gpu):.2f} ms/帧（含 D2H 同步；"
          f"服务端 GPU 路径里不需要回读）")
    print(f"  对照：Node 里真 JS encodePassage 单帧 {statistics.median([x['jsMs'] for x in meta['frames']]):.0f} ms"
          f"（浏览器主线程实测 92~114 ms）")
    # 端到端：同一帧分别发 range+passage（旧口径）与 range-only（?pas=0），响应必须逐字节相同
    import subprocess, urllib.request
    if a.http:
        env = dict(os.environ, BEV_CKPT=os.path.abspath(os.path.join(HERE, a.ckpt)),
                   BEV_PORT=str(a.port), PYTHONIOENCODING="utf-8")
        log = open(os.path.join(HERE, "_smoke", f"pas-http-{a.port}.log"), "w", encoding="utf-8")
        proc = subprocess.Popen([sys.executable, "bev-serve.py"], cwd=HERE, env=env, stdout=log, stderr=subprocess.STDOUT)
        base = f"http://127.0.0.1:{a.port}"
        for _ in range(180):
            try:
                urllib.request.urlopen(base + "/health", timeout=5); break
            except Exception: time.sleep(1)
        def post(u, b):
            rq = urllib.request.Request(u, data=b, headers={"Content-Type": "application/octet-stream"})
            with urllib.request.urlopen(rq, timeout=120) as r: return r.read()
        same = 0
        for f in range(n):
            m = idx["frames"][f]; off = m["off"]
            rg = mm[off:off + RANGE_BYTES].tobytes()
            # 分片布局 = range | label | passage —— passage 在 label 之后（这里踩过一次，读成了 label）
            ps = mm[off + RANGE_BYTES + PAS_BYTES: off + RANGE_BYTES + 2 * PAS_BYTES].tobytes()
            a1 = post(base + "/bev2", rg + ps)          # 旧口径：客户端 passage
            a2 = post(base + "/bev2?pas=0", rg)         # 新口径：服务端算 passage
            same += int(a1 == a2)
        print(f"\n=== 端到端：客户端 passage vs 服务端 passage（{n} 帧）===")
        print(f"  /bev2 响应逐字节相同 {same}/{n} — {'PASS' if same == n else 'FAIL'}")
        proc.terminate()
        try: proc.wait(timeout=15)
        except subprocess.TimeoutExpired: proc.kill()
        log.close()
        ok2 = same == n
    else:
        ok2 = True
    ok = (tot_diff == 0 or (worst[0] <= 1 and tot_diff / tot_cells <= 0.001)) and ok2
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())



