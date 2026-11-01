# check-stream.py — 流式第一阶段（/push + /latest）的验收测试：基线 / 流式 / 过载三段。
#
# 验收条件（父代理给的）：
#   ① 基线：/bev2 单次推理 p50/p95、端到端往返 p50/p95、200 帧串行吞吐
#   ② 流式：200 帧走 /push + /latest 的端到端延迟 p50/p95、丢帧率、推理吞吐
#   ③ 过载：故意压 ~100 帧/s，验证队列长度恒为 1（dropped 单调增、内存不涨）且端到端延迟**不随时间增长**
#   ④ 推理耗时拆分（预处理/pillar/前向/后处理）百分比
#
# 用法：
#   python check-stream.py --ckpt model/bev10.pt --port 8820                 # 全跑
#   python check-stream.py --ckpt model/bev10.pt --port 8820 --skip-baseline # 只跑流式
import argparse, json, os, statistics, subprocess, sys, threading, time, urllib.error, urllib.request
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bev_common import CLS_NAMES, N, load_shard, list_shards

RANGE_BYTES, PAS_BYTES = 128 * 1024 * 2, N * N
HEAD_BYTES = RANGE_BYTES + PAS_BYTES          # HTTP 请求体 = range + passage
MASK = 0xFFFFFFFF                             # 协议里 t_ms 是 uint32（epoch ms 低位）
FRAME_BYTES = RANGE_BYTES + 2 * PAS_BYTES     # 分片里每帧 = range + label + passage


def pctl(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))] if v else float("nan")


def build_pool(spec, need):
    root = spec if os.path.isdir(spec) else os.path.join(HERE, spec)
    shards = [root] if os.path.exists(os.path.join(root, "index.json")) else list_shards(root)
    pool = []
    any_cls = bool(os.environ.get("BEV_ANY_CLASSES"))     # 只量延迟时可放行旧类别表的分片
    for sh in shards:
        idx, mm = load_shard(sh)
        if idx.get("classes") != CLS_NAMES and not any_cls:
            continue
        for m in idx["frames"]:
            off = m["off"]
            # 每帧 = range(262144) | label(65536) | passage(65536)；请求体只要 range + passage
            pool.append((mm[off:off + RANGE_BYTES].tobytes(),
                         mm[off + RANGE_BYTES + PAS_BYTES: off + FRAME_BYTES].tobytes()))
            if len(pool) >= need:
                return pool, sh
    if not pool:
        raise SystemExit(f"没有可用分片：{spec}")
    return pool, shards[0]


def post(url, body, timeout=300):
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/octet-stream"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"POST {url} -> HTTP {e.code}: {e.read()[:200]!r}（body {len(body)} B）") from None


def get(url, timeout=60):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="model/bev10.pt")
    ap.add_argument("--port", type=int, default=8820)
    ap.add_argument("--dir", default="data/v4")
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--overload-frames", type=int, default=300)
    ap.add_argument("--overload-rate", type=float, default=100.0, help="过载阶段的提交速率（帧/s）")
    ap.add_argument("--stream-rate", type=float, default=3.0, help="流式阶段的目标提交速率（帧/s）")
    ap.add_argument("--skip-baseline", action="store_true")
    ap.add_argument("--label", default="stream")
    ap.add_argument("--no-pas", action="store_true", help="只发 range（passage 由服务端算）")
    a = ap.parse_args()
    pool, shard = build_pool(a.dir, max(a.frames, a.overload_frames))
    print(f"帧池 {len(pool)} 帧（{os.path.basename(shard)} 起）")
    ckpt = os.path.abspath(os.path.join(HERE, a.ckpt))
    log_path = os.path.join(HERE, "_smoke", f"stream-{a.port}.log")
    env = dict(os.environ, BEV_CKPT=ckpt, BEV_PORT=str(a.port), BEV_PROFILE="1", PYTHONIOENCODING="utf-8")
    logf = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen([sys.executable, "bev-serve.py"], cwd=HERE, env=env,
                            stdout=logf, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{a.port}"
    for _ in range(180):
        try:
            st, b = get(base + "/health", timeout=5)
            if st == 200:
                h = json.loads(b); break
        except Exception:
            pass
        if proc.poll() is not None:
            raise SystemExit("服务起不来：" + open(log_path, encoding="utf-8", errors="replace").read()[-800:])
        time.sleep(1)
    print(f"/health {json.dumps(h, ensure_ascii=False)}")
    assert "stream" in h, "/health 缺 stream 字段"
    res = {"ckpt": a.ckpt, "shard": os.path.basename(shard), "frames": a.frames}

    def rss_mb():
        try:
            import psutil
            return round(psutil.Process(proc.pid).memory_info().rss / 1048576, 1)
        except Exception:
            return None

    # ---------------- ① 基线：/bev2 同步 ----------------
    if not a.skip_baseline:
        for i in range(5):
            post(base + "/bev2", pool[i][0] + pool[i][1])
        rtt = []
        t_all = time.perf_counter()
        for i in range(a.frames):
            rg, ps = pool[i % len(pool)]
            t0 = time.perf_counter()
            post(base + "/bev2", rg + ps)
            rtt.append((time.perf_counter() - t0) * 1e3)
        el = time.perf_counter() - t_all
        print(f"\n=== ① 基线 /bev2（同步，{a.frames} 帧）===")
        print(f"端到端往返 ms: p50 {pctl(rtt,.5):.0f} | p95 {pctl(rtt,.95):.0f} | mean {statistics.mean(rtt):.0f}")
        print(f"串行吞吐 {a.frames/el:.2f} 帧/s")
        res["baseline"] = dict(rtt_p50=pctl(rtt, .5), rtt_p95=pctl(rtt, .95), fps=a.frames / el)

    # ---------------- ② 流式：/push + /latest，按面板速率 ----------------
    def stream_run(n, rate, tag):
        """返回 (e2e 延迟列表, dropped, 提交数, 推理吞吐, 每帧 e2e 时间序列)。"""
        import bisect
        st0, b0 = get(base + "/health"); h0 = json.loads(b0)
        seq0, drop0 = h0["stream"]["seq"], h0["stream"]["dropped"]
        submit = {}                      # 客户端提交时刻(ms) -> 客户端 perf 时刻
        sub_keys = []
        e2e, e2e_srv, order = [], [], []
        stop = threading.Event()
        st, b = get(base + "/latest?since=0")
        last_seq = int.from_bytes(b[:4], "little") if st == 200 and len(b) >= 8 else 0

        def poller():
            nonlocal last_seq
            while not stop.is_set():
                st, b = get(base + f"/latest?since={last_seq}")
                if st == 200 and len(b) > 8:
                    seq = int.from_bytes(b[:4], "little")
                    t_ms = int.from_bytes(b[4:8], "little")     # uint32：epoch ms 的**低位**
                    now_ms = time.time() * 1000
                    last_seq = seq
                    # 协议里 t_ms 是 uint32 低位，客户端提交时刻必须同样取低位再比，否则永远配不上
                    e2e_srv.append((int(now_ms) & MASK) - t_ms & MASK)
                    i = bisect.bisect_left(sub_keys, t_ms)
                    cand = [sub_keys[j] for j in (i - 1, i) if 0 <= j < len(sub_keys)]
                    if cand:
                        k = min(cand, key=lambda x: min((x - t_ms) & MASK, (t_ms - x) & MASK))
                        if min((k - t_ms) & MASK, (t_ms - k) & MASK) <= 100:
                            e2e.append(now_ms - submit[k])
                            order.append((submit[k], e2e[-1]))
                else:
                    time.sleep(0.0008)
        th = threading.Thread(target=poller, daemon=True); th.start()
        t_start = time.perf_counter()
        for i in range(n):
            rg, ps = pool[i % len(pool)]
            want = t_start + i / rate
            dt = want - time.perf_counter()
            if dt > 0: time.sleep(dt)
            exact = time.time() * 1000
            key = int(exact) & MASK
            submit[key] = exact
            bisect.insort(sub_keys, key)
            post(base + ("/push?pas=0" if a.no_pas else "/push"), rg if a.no_pas else rg + ps)  # 立即 202
        # 等最后一帧的结果落地（最多 3 s）
        t_end = time.perf_counter() + 3.0
        while time.perf_counter() < t_end:
            st, b = get(base + "/health"); hh = json.loads(b)
            if hh["stream"]["seq"] >= seq0 + 1 and hh["stream"]["queued"] == 0 and \
               (hh["stream"]["dropped"] + len(e2e)) >= (hh["stream"]["seq"] - seq0):
                break
            time.sleep(0.02)
        time.sleep(0.15)
        stop.set(); th.join(timeout=1.0)
        st, b = get(base + "/health"); h1 = json.loads(b)
        seqs = h1["stream"]["seq"] - seq0
        drops = h1["stream"]["dropped"] - drop0
        dur = time.perf_counter() - t_start
        print(f"\n=== ② 流式 /push+/latest（{tag}：提交 {n} 帧 @ {rate:g} 帧/s）===")
        print(f"服务端完成推理 {seqs} 帧（{seqs/dur:.2f} 帧/s） | 丢掉 {drops} 帧"
              f"（丢帧率 {100*drops/max(1,n):.1f}%） | 槽位 queued={h1['stream']['queued']}")
        if e2e:
            print(f"端到端延迟 ms（客户端提交 -> 拿到对应结果）: p50 {pctl(e2e,.5):.0f} | "
                  f"p95 {pctl(e2e,.95):.0f} | max {max(e2e):.0f} | n={len(e2e)}")
            print(f"服务端侧延迟 ms（服务端收到 -> 客户端拿到，不含提交开销）: "
                  f"p50 {pctl(e2e_srv,.5):.0f} | p95 {pctl(e2e_srv,.95):.0f}")
        else:
            print("端到端延迟：没配上（t_ms 匹配失败）")
        return e2e, drops, n, seqs / dur, order, h1

    e2e_b, drop_b, n_b, fps_b, order_b, h_b = stream_run(a.frames, a.stream_rate, "面板速率")
    res["stream"] = dict(n=n_b, dropped=drop_b, drop_rate=drop_b / max(1, n_b), fps=fps_b,
                         e2e_p50=pctl(e2e_b, .5), e2e_p95=pctl(e2e_b, .95))

    # ---------------- ③ 过载：~100 帧/s ----------------
    r_before = rss_mb()
    e2e_o, drop_o, n_o, fps_o, order_o, h_o = stream_run(a.overload_frames, a.overload_rate, "过载")
    r_after = rss_mb()
    print(f"\n=== ③ 过载对照（关键：延迟不随时间增长）===")
    print(f"提交 {n_o} 帧，服务端只算了 {h_o['stream']['seq'] - h_b['stream']['seq']} 帧"
          f"（{fps_o:.2f} 帧/s），丢掉 {drop_o} 帧 = {100*drop_o/max(1,n_o):.1f}%")
    print(f"槽位容量验证：/health queued={h_o['stream']['queued']}（必须 <= 1，队列不存在）"
          f" | dropped 单调增 {h_b['stream']['dropped']} -> {h_o['stream']['dropped']}")
    if r_before is not None and r_after is not None:
        print(f"服务端 RSS {r_before} MB -> {r_after} MB（增量 {r_after-r_before:+.1f} MB）")
    else:
        print("服务端 RSS 未测（没装 psutil）；内存恒定由\"槽位容量 1 + 每帧 384 KB\"结构性保证")
    if order_o:
        half = len(order_o) // 2
        f = [d for _, d in order_o[:half]]; s = [d for _, d in order_o[half:]]
        print(f"端到端延迟前半段 p50 {pctl(f,.5):.0f} / 后半段 p50 {pctl(s,.5):.0f} ms "
              f"（差值 {pctl(s,.5)-pctl(f,.5):+.0f} ms —— 不增长才说明没积压）")
        print(f"过载下端到端: p50 {pctl(e2e_o,.5):.0f} | p95 {pctl(e2e_o,.95):.0f} | max {max(e2e_o):.0f} ms")
        res["overload"] = dict(n=n_o, dropped=drop_o, drop_rate=drop_o / max(1, n_o), fps=fps_o,
                               e2e_p50=pctl(e2e_o, .5), e2e_p95=pctl(e2e_o, .95),
                               first_half_p50=pctl(f, .5), second_half_p50=pctl(s, .5),
                               rss_before=r_before, rss_after=r_after)

    # ---------------- ④ 推理耗时拆分 ----------------
    logf.flush(); time.sleep(0.4)
    txt = open(log_path, encoding="utf-8", errors="replace").read()
    prof = {}
    for line in txt.splitlines():
        if "PROF" in line:
            for kv in line.split("PROF", 1)[1].split():
                k, _, v = kv.partition("=")
                try:                       # PROF 行里现在还有 pas=client/server 这类非数值字段
                    prof.setdefault(k, []).append(float(v))
                except ValueError:
                    pass
    if prof:
        ktot = "total" if "total" in prof else ("gpu_total" if "gpu_total" in prof else None)
        tot = statistics.median(prof[ktot]) if ktot else float("nan")
        print(f"\n=== ④ 推理耗时拆分（中位数，{len(prof[ktot]) if ktot else 0} 次，服务端 total {tot:.0f} ms）===")
        for k in ["decode", "pillar", "prep", "forward", "post", "occ_gate", "h2d_kb", "d2h_kb", "transfers", "gpu_total"]:
            if k in prof:
                med = statistics.median(prof[k])
                if k in ("h2d_kb", "d2h_kb", "transfers"):
                    print(f"  {k:<9} {med:8.1f}（KB/次数，非耗时）")
                else:
                    print(f"  {k:<9} {med:7.1f} ms  {100*med/tot:5.1f}%")
        res["breakdown"] = {k: statistics.median(v) for k, v in prof.items() if v}   # 空列表（pas=client 那种非数值字段）跳过
        res["infer_p50"] = tot
        res["infer_p95"] = pctl(prof[ktot], .95) if ktot else float("nan")
        print(f"  单次推理 total: p50 {tot:.0f} ms | p95 {pctl(prof[ktot],.95) if ktot else float('nan'):.0f} ms")

    # ---------------- ⑤ 协议细节断言（202 空体 / 204 无新结果 / 旧路由仍在）----------------
    print("\n=== ⑤ 协议断言 ===")
    # 顺序很重要：**先测 204 再 /push**。GPU 路径下一次推理只要 ~18 ms，先推一帧再查 /latest
    # 很可能已经有新结果了 —— 那时返回 200 是正确行为，不是协议错（第一版断言就这么误报过）。
    time.sleep(0.3)                                   # 让在途的帧都落定
    st, bb = get(base + "/health"); hs = json.loads(bb)["stream"]
    st2, b2 = get(base + f"/latest?since={hs['seq']}")
    print(f"  [{'PASS' if st2 == 204 else 'FAIL'}] 空转时 GET /latest?since=<当前 seq> -> {st2}"
          f"（无新结果必须 204）")
    st, b = post(base + ("/push?pas=0" if a.no_pas else "/push"), pool[0][0] if a.no_pas else pool[0][0] + pool[0][1])
    print(f"  [{'PASS' if st == 202 and b == b'' else 'FAIL'}] POST /push -> {st} 且空体（{len(b)}B）")
    time.sleep(0.4)
    st3, b3 = get(base + f"/latest?since={hs['seq']}")
    ok3 = st3 == 200 and len(b3) == 8 + 2 * N * N and int.from_bytes(b3[:4], "little") > hs["seq"]
    print(f"  [{'PASS' if ok3 else 'FAIL'}] 等一帧后 /latest -> {st3}，长度 {len(b3)}"
          f"（应为 {8 + 2 * N * N} = seq4 + t_ms4 + sem65536 + occ65536）")
    st4, b4 = post(base + "/bev2", pool[0][0] + pool[0][1])
    print(f"  [{'PASS' if st4 == 200 and len(b4) == 2 * N * N else 'FAIL'}] 旧 POST /bev2 -> {st4}，"
          f"{len(b4)}B（协议一字未改）")
    st5, b5 = post(base + "/bev", pool[0][0] + pool[0][1])
    print(f"  [{'PASS' if st5 == 200 and len(b5) == N * N else 'FAIL'}] 旧 POST /bev -> {st5}，{len(b5)}B")
    res["protocol"] = dict(push_202=(st == 202 and b == b""), latest_204=(st2 == 204),
                           latest_len_ok=ok3, bev2_ok=(st4 == 200 and len(b4) == 2 * N * N),
                           bev_ok=(st5 == 200 and len(b5) == N * N))
    proc.terminate()
    try: proc.wait(timeout=15)
    except subprocess.TimeoutExpired: proc.kill()
    logf.close()
    out = os.path.join(HERE, "_smoke", f"stream-{a.label}.json")
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n结果已存", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())








