"""批量跑 GS 教师：对已有 autolabel.json、帧数 >= 60、还没有 teacher/orbit.json 的片段，依次 fit + render。
可断点续跑；自动标注还在跑时，--watch 会每 2 分钟重扫一次，直到没有新片段且自动标注都完成。

用法: python batch.py E:/reality-data/clips-v1 [--iters 6000 --frame-step 2 --views 6 --watch]
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


def todo(root, prefixes):
    out = []
    for d in sorted(os.listdir(root)):
        p = os.path.join(root, d)
        if not d.startswith(prefixes) or not os.path.isfile(os.path.join(p, "autolabel.json")):
            continue
        if os.path.isfile(os.path.join(p, "teacher", "orbit.json")):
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
    a = ap.parse_args()
    log = open(os.path.join(a.root, "..", "teacher-batch.log"), "a", encoding="utf-8")
    pre = tuple(a.prefix.split(","))
    idle = 0
    while True:
        jobs = todo(a.root, pre)
        if not jobs:
            if not a.watch or idle >= 15:     # 连续 30 分钟没有新片段就结束
                break
            idle += 1
            time.sleep(120)
            continue
        idle = 0
        for p in jobs:
            t0 = time.time()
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
            line = f"[{time.strftime('%H:%M:%S')}] {'OK ' if ok else 'ERR'} {os.path.basename(p)} {time.time() - t0:.0f}s {last}"
            print(line, flush=True)
            log.write(line + "\n"); log.flush()


if __name__ == "__main__":
    main()
