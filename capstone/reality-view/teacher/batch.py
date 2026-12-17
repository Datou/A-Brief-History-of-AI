"""默认复用统一重建权重，无逐片段优化。旧 fit + render 仅 --legacy-fit 显式启用。
可断点续跑；自动标注还在跑时，--watch 会每 2 分钟重扫一次，直到没有新片段且自动标注都完成。

用法: python batch.py E:/reality-data/coverage-v2 --shared-checkpoint <best.pt> --frame-step 8
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


def current(p):
    """教师是否为当前版本：位姿图自动标注 + 远景层（metrics 里有 n_far_init）。"""
    m = os.path.join(p, "teacher", "metrics.json")
    if not os.path.isfile(os.path.join(p, "teacher", "orbit.json")) or not os.path.isfile(m):
        return False
    with open(m, encoding="utf-8") as f:
        return "n_far_init" in json.load(f)


def todo(root, prefixes):
    out = []
    for d in sorted(os.listdir(root)):
        p = os.path.join(root, d)
        if not d.startswith(prefixes) or not os.path.isfile(os.path.join(p, "autolabel.json")):
            continue
        with open(os.path.join(p, "autolabel.json"), encoding="utf-8") as f:
            if "pose_graph" not in json.load(f):      # 还没用位姿图重做自动标注，先等
                continue
        if current(p):
            continue
        with open(os.path.join(p, "index.json"), encoding="utf-8") as f:
            if len(json.load(f)["frames"]) < 60:
                continue
        out.append(p)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--iters", type=int, default=6000)
    ap.add_argument("--frame-step", type=int, default=2)
    ap.add_argument("--views", type=int, default=6)
    ap.add_argument("--prefix", default="tr-,hw-,te-,th-")
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--shared-checkpoint", help="统一道路/车辆重建权重；默认路径必须显式提供")
    ap.add_argument("--shared-name", default="teacher-unified-v3", help="共享窗口快照输出目录名")
    ap.add_argument("--legacy-fit", action="store_true", help="仅用于旧教师对照，逐片段优化")
    a = ap.parse_args()
    if a.legacy_fit and a.shared_checkpoint:
        ap.error("--legacy-fit and --shared-checkpoint are mutually exclusive")
    if not a.legacy_fit:
        if not a.shared_checkpoint or not os.path.isfile(a.shared_checkpoint):
            ap.error("默认使用统一重建，请提供 --shared-checkpoint；旧逐片段拟合须显式 --legacy-fit")
        if a.watch:
            ap.error("共享预测当前不支持 --watch，请在素材完成后运行")
        if a.frame_step < 1:
            ap.error("--frame-step must be positive")
        pre = tuple(a.prefix.split(","))
        for name in sorted(os.listdir(a.root)):
            p = os.path.join(a.root, name)
            if not name.startswith(pre) or not os.path.isfile(os.path.join(p, "autolabel.json")):
                continue
            with open(os.path.join(p, "index.json"), encoding="utf-8") as f:
                n = len(json.load(f)["frames"])
            frames = list(range(8, n - 8, a.frame_step))
            if not frames:
                continue
            subprocess.run([PY, "-u", os.path.join(HERE, "..", "unified", "infer.py"), p,
                            "--checkpoint", a.shared_checkpoint, "--out", os.path.join(p, a.shared_name),
                            "--frames", *map(str, frames)], check=True)
        return
    log = open(os.path.join(a.root, "..", "teacher-batch.log"), "a", encoding="utf-8")
    pre = tuple(a.prefix.split(","))
    idle = 0
    while True:
        jobs = todo(a.root, pre)
        if not jobs:
            if not a.watch or idle >= 30:     # 连续 60 分钟没有新片段就结束（自动标注比教师慢，要多等）
                break
            idle += 1
            time.sleep(120)
            continue
        idle = 0
        for p in jobs:
            t0 = time.time()
            # 旧版教师产物（逐帧 ICP 位姿、无远景层）和基于它编码的学生潜变量一并作废
            shutil.rmtree(os.path.join(p, "teacher"), ignore_errors=True)
            try:
                os.remove(os.path.join(p, "student_latents.npz"))
            except OSError:
                pass
            r1 = subprocess.run([PY, "-u", "-X", "utf8", os.path.join(HERE, "fit.py"), p, "--iters", str(a.iters)],
                                capture_output=True, text=True, encoding="utf-8", errors="replace")
            ok = r1.returncode == 0
            if ok:
                r2 = subprocess.run([PY, "-u", "-X", "utf8", os.path.join(HERE, "render.py"), p, "--frame-step", str(a.frame_step),
                                     "--views", str(a.views)], capture_output=True, text=True, encoding="utf-8", errors="replace")
                ok = r2.returncode == 0
            last = (r1.stdout.strip().splitlines() or [""])[-1] if r1.returncode == 0 else r1.stderr[-600:]
            if ok:
                last += " | " + ((r2.stdout.strip().splitlines() or [""])[-1])
            elif r1.returncode == 0:
                last += " | render 失败: " + r2.stderr[-600:]
            # Preserve fitted weights for reuse/review; never require a fresh fit to recover them.
            line = f"[{time.strftime('%H:%M:%S')}] {'OK ' if ok else 'ERR'} {os.path.basename(p)} {time.time() - t0:.0f}s {last}"
            print(line, flush=True)
            log.write(line + "\n"); log.flush()


if __name__ == "__main__":
    main()
