# check-serve2.py — 推理服务 v2 协议的自检：起一个真的 bev-serve.py，用真帧打 HTTP，逐条验收。
#
# 覆盖：
#   GET  /health  6 个必须字段（ok/ckpt/classes/params/dev/has_camera）
#   POST /bev2    body = range(262144) + passage(65536) [+ 相机 JPEG] -> 语义 65536 | 占据 65536
#   POST /bev     同一个 body -> 只回语义 65536，且与 /bev2 的语义半张**逐字节相同**（同一条推理路径）
#   占据取值只有 0/1/2；且 occ==0 <=> occupancy_from_range 的几何 unknown（门控口径一致）
#   语义在 pas<=0 的格上必须为 0（可观测域门控，沿用旧做法）
#   带相机图 vs 不带相机图：融合 ckpt 必须走不同分支（输出应不同）；纯雷达 ckpt 忽略相机字节
#   短包 -> 400；同一请求重发 -> 输出逐字节一致（可复现）
#
# 用法：
#   python check-serve2.py --ckpt model/smoke-fusion-v2.pt --port 8791
#   python check-serve2.py --ckpt model/smoke-v2.pt --port 8792      # 纯雷达 ckpt
import argparse, json, os, subprocess, sys, time, urllib.error, urllib.request
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bev_common import (CLS_NAMES, N, OCC_UNKNOWN, OCC_FREE, OCC_OCCUPIED, load_shard,
                        list_shards, direction_table, occupancy_from_range)

RANGE_BYTES, PAS_BYTES = 128 * 1024 * 2, N * N
HEAD_BYTES = RANGE_BYTES + PAS_BYTES
CASES = []


def case(name, ok, detail=""):
    CASES.append((name, ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{': ' + detail if detail else ''}", flush=True)


def post(url, body, timeout=120):
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/octet-stream"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read()


def get(url, timeout=120):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.status, r.read()


def pick_frame():
    """找一个有相机图、且已写完的**当前类别表**分片，返回 (range, passage, jpeg, 分片目录, 帧元数据, index)。"""
    root = os.environ.get("BEV_DATA", os.path.join(HERE, "data", "v4"))
    for sh in list_shards(root):
        idx, mm = load_shard(sh)
        if idx.get("classes") != CLS_NAMES or "camera" not in idx:
            continue
        m = idx["frames"][0]
        nch, az = idx["lidar"]["channels"], idx["lidar"]["azimuths"]
        rng = mm[m["off"]:m["off"] + nch * az * 2].tobytes()
        pas = mm[m["off"] + nch * az * 2: m["off"] + nch * az * 2 + PAS_BYTES].tobytes()
        img_path = os.path.join(sh, m["img"])
        jpg = open(img_path, "rb").read() if os.path.exists(img_path) else b""
        return rng, pas, jpg, sh, m, idx
    raise SystemExit(f"没找到可用的融合分片（{root} 可能还在采集，或用 BEV_DATA 指定目录）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="model/smoke-fusion-v2.pt")
    ap.add_argument("--port", type=int, default=8791)
    ap.add_argument("--log", default="")
    ap.add_argument("--legacy-classes", action="store_true",
                    help="载入的是旧类别表 ckpt（例如 6 类的 model/bev.pt）时放行 classes 检查")
    a = ap.parse_args()
    ckpt = os.path.abspath(os.path.join(HERE, a.ckpt))
    log_path = a.log or os.path.join(HERE, "_smoke", f"serve-{a.port}.log")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    base = f"http://127.0.0.1:{a.port}"

    rng, pas, jpg, sh, meta, idx = pick_frame()
    print(f"ckeckpoint {ckpt}\n测试帧 {os.path.basename(sh)} off={meta['off']} 相机图 {len(jpg)}B")
    # 服务端只用 **ckpt 里的** lidar 参数解算（协议里没有配置字段），所以对拍也要用 ckpt 的配置；
    # 如果分片的配置和 ckpt 不一致，几何本来就会差——这个必须显式报出来，不能静默。
    import torch
    ck_lidar = torch.load(ckpt, map_location="cpu", weights_only=False)["lidar"]
    keys = ("channels", "azimuths", "range", "mountAhead", "mountHeight")
    same_cfg = all(ck_lidar.get(k) == idx["lidar"].get(k) for k in keys)
    print(f"ckpt lidar   { {k: ck_lidar.get(k) for k in keys} }")
    print(f"分片 lidar   { {k: idx['lidar'].get(k) for k in keys} }")
    print(f"起服务：BEV_CKPT={a.ckpt} BEV_PORT={a.port}（日志 {log_path}）")
    env = dict(os.environ, BEV_CKPT=ckpt, BEV_PORT=str(a.port), PYTHONIOENCODING="utf-8")
    logf = open(log_path, "w", encoding="utf-8")
    srv = subprocess.Popen([sys.executable, "bev-serve.py"], cwd=HERE, env=env, stdout=logf, stderr=subprocess.STDOUT)
    try:
        health = None
        for _ in range(120):
            if srv.poll() is not None:
                raise SystemExit(f"服务起不来，日志见 {log_path}")
            try:
                st, body = get(base + "/health", timeout=5); health = json.loads(body); break
            except Exception:
                time.sleep(1)
        if health is None:
            raise SystemExit(f"60s 内 /health 没起来，日志见 {log_path}")
        print(f"/health -> {json.dumps(health, ensure_ascii=False)}")

        need = {"ok", "ckpt", "classes", "params", "dev", "has_camera"}
        case("/health 字段齐全", need <= set(health), f"缺 {sorted(need - set(health))}" if not need <= set(health) else "")
        if a.legacy_classes:
            print(f"    （--legacy-classes：classes 一致性检查放行，/health 实际报 {health['classes']}）")
        else:
            case("/health.classes 与代码一致", health["classes"] == CLS_NAMES, f"{health['classes']}")
        case("/health.ckpt 是本次载入的", os.path.abspath(health["ckpt"]) == ckpt, health["ckpt"])
        has_cam = bool(health["has_camera"])

        st, out = post(base + "/bev2", rng + pas)
        case("/bev2 长度 = 2*65536", len(out) == 2 * N * N and st == 200, f"{len(out)}B")
        sem = np.frombuffer(out[:N * N], dtype=np.uint8).reshape(N, N)
        occ = np.frombuffer(out[N * N:], dtype=np.uint8).reshape(N, N)
        pas_np = np.frombuffer(pas, dtype=np.uint8).reshape(N, N)
        geo = occupancy_from_range(np.frombuffer(rng, dtype=np.uint16).reshape(
            ck_lidar["channels"], ck_lidar["azimuths"]), direction_table(ck_lidar), ck_lidar)

        case("分片 lidar 配置与 ckpt 一致（服务端按 ckpt 配置解算）", same_cfg,
             "一致" if same_cfg else "不一致！几何/语义会按 ckpt 的外参算，这一帧的解算与采集配置不符")
        case("占据取值只有 0/1/2", set(np.unique(occ).tolist()) <= {0, 1, 2}, f"{sorted(np.unique(occ).tolist())}")
        gate_ok = bool(((occ == OCC_UNKNOWN) == (geo == OCC_UNKNOWN)).all())
        case("occ==0 <=> 几何 unknown（门控口径一致）", gate_ok,
             f"不一致 {(int(((occ == OCC_UNKNOWN) != (geo == OCC_UNKNOWN)).sum()))} 格")
        case("语义在 pas<=0 的格上为 0", bool((sem[pas_np <= 0] == 0).all()),
             f"pas<=0 共 {int((pas_np <= 0).sum())} 格，非 0 的 {int((sem[pas_np <= 0] != 0).sum())} 格")
        sh_ = {CLS_NAMES[i]: int((sem == i).sum()) for i in range(len(CLS_NAMES)) if (sem == i).any()}
        oh = {"unknown": int((occ == OCC_UNKNOWN).sum()), "free": int((occ == OCC_FREE).sum()),
              "occupied": int((occ == OCC_OCCUPIED).sum())}
        print(f"    语义直方图 {sh_}\n    占据直方图 {oh}")
        print(f"    占据 vs 几何（有证据域）：一致 {100*float((occ[geo>0]==geo[geo>0]).mean()):.2f}%"
              f"（网络改判 {int((occ[geo>0]!=geo[geo>0]).sum())} 格）")

        st, out1 = post(base + "/bev", rng + pas)
        case("/bev 长度 = 65536", len(out1) == N * N and st == 200, f"{len(out1)}B")
        case("/bev 与 /bev2 的语义半张逐字节相同（同一条推理路径）", out1 == out[:N * N])
        st, out2 = post(base + "/bev2", rng + pas)
        case("重发同一请求 -> 输出逐字节一致", out2 == out)
        try:
            post(base + "/bev2", rng[:1000])
            case("短包 -> 400", False, "居然返回 200")
        except urllib.error.HTTPError as e:
            case("短包 -> 400", e.code == 400, f"{e.code}")

        if jpg:
            st, outc = post(base + "/bev2", rng + pas + jpg)
            semc = np.frombuffer(outc[:N * N], dtype=np.uint8).reshape(N, N)
            occc = np.frombuffer(outc[N * N:], dtype=np.uint8).reshape(N, N)
            diff = int((semc != sem).sum())
            case("带相机图 /bev2 长度正确", len(outc) == 2 * N * N, f"{len(outc)}B")
            if has_cam:
                case("融合 ckpt：带相机图确实换了分支（输出有差异）", diff > 0,
                     f"语义差异 {diff}/{N*N} 格，占据差异 {int((occc != occ).sum())} 格")
            else:
                case("纯雷达 ckpt：相机字节被忽略（输出不变）", diff == 0, f"语义差异 {diff} 格")
        else:
            print("    该分片没有相机图，跳过相机分支测试")
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=15)
        except subprocess.TimeoutExpired:
            srv.kill()
        logf.close()
        print(f"服务已停。日志尾部：")
        for line in open(log_path, encoding="utf-8", errors="replace").read().strip().splitlines()[-6:]:
            print("    " + line)

    n_ok = sum(1 for _, o in CASES if o)
    print(f"\n结论：{n_ok}/{len(CASES)} 项通过")
    print("PASS" if n_ok == len(CASES) else "FAIL")
    return 0 if n_ok == len(CASES) else 1


if __name__ == "__main__":
    sys.exit(main())
