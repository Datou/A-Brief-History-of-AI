import traceback, torch, numpy as np
try:
    from bev_common import CLS_NAMES, N, direction_table, load_shard, frame_points, load_labels, pillarize, BEVNet
    ck = torch.load("model/bev.pt", map_location="cpu", weights_only=False)
    print("ckpt keys:", list(ck.keys()))
    print("lidar:", ck["lidar"])
    m = BEVNet(len(CLS_NAMES)).eval(); m.load_state_dict(ck["state"])
    print("模型载入 OK, 参数", sum(p.numel() for p in m.parameters()))
    lidar = ck["lidar"]; nch, az = lidar["channels"], lidar["azimuths"]
    tab = direction_table(lidar)
    idx, mm = load_shard("data/test-traffic")
    meta = idx["frames"][0]
    pts = frame_points(mm, meta, tab, lidar, nch, az)
    c, f, mk = pillarize(pts)
    print("pts", pts.shape, "pillars", tuple(c.shape), "feats", tuple(f.shape))
    lab, pas = load_labels(mm, meta["off"], nch, az)
    with torch.no_grad():
        out = m([c], [f], [mk], torch.from_numpy(pas.astype(np.float32) / 8.0)[None])
    print("前向 OK, 输出", tuple(out.shape))
except Exception:
    traceback.print_exc()