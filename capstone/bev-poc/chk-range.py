import json, numpy as np, sys
for d in sys.argv[1:]:
    idx = json.load(open(d + "/index.json")); L = idx["lidar"]
    n = L["channels"] * L["azimuths"]; fr = idx["frames"]
    mm = np.memmap(d + "/frames.bin", dtype=np.uint8, mode="r")
    bad = 0
    for k in range(min(3, len(fr))):
        off = fr[k]["off"]
        rng = np.frombuffer(mm[off:off + n * 2].tobytes(), dtype=np.uint16)
        lab = np.frombuffer(mm[off + n * 2:off + n * 2 + 65536].tobytes(), dtype=np.uint8)
        pas = np.frombuffer(mm[off + n * 2 + 65536:off + n * 2 + 131072].tobytes(), dtype=np.uint8)
        nz = np.count_nonzero(rng)
        ok = abs(nz - fr[k]["pts"]) <= 2
        bad += 0 if ok else 1
        print(f'  {d} 帧{k}: 距离图像非零 {nz} vs index.pts {fr[k]["pts"]} {"OK" if ok else "不一致!"} | 标签>0 {(lab>0).sum()} 通过图>0 {(pas>0).sum()}')
    print(f'  -> {d}: {len(fr)} 帧, 抽查 {"通过" if bad == 0 else "失败"}')