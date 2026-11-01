import json, os, sys
import numpy as np, torch
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from light_common import LIGHT_LABELS, LIGHT_CROP, load_light
idx = json.load(open(os.path.join(HERE, "data", "lights", "index.json")))
N, CROP, frames = idx["count"], idx["crop"], idx["frames"]
seen = set(); keep = []
for i, f in enumerate(frames):
    k = (f["seed"], f["node"], f["approach"], f["idx"], f["t"], f["px"], f["py"])
    if k in seen: continue
    seen.add(k); keep.append(i)
keep = np.array(keep)
print(f"总行数 {N} -> 去重 {len(keep)} 行（重复 {(N-len(keep))/N:.1%}）")
X = np.memmap(os.path.join(HERE, "data", "lights", "crops.bin"), dtype=np.uint8, mode="r", shape=(N, CROP, CROP, 3))
F = [frames[k] for k in keep]                       # 去重后的 meta（索引一一对应）
y = np.array([LIGHT_LABELS.index(f["label"]) for f in F])
seed = np.array([f["seed"] for f in F])
te = np.where(np.isin(seed, [9003, 9004, 9005, 9006]))[0]
x = torch.from_numpy(np.asarray(X[keep[te]]).astype(np.float32) / 255).permute(0, 3, 1, 2).contiguous()
net, _ = load_light(os.path.join(HERE, "model", "light.pt"), "cpu")
with torch.no_grad():
    P = torch.cat([net(x[i:i+512]).softmax(1) for i in range(0, x.shape[0], 512)]).numpy()
yt = y[te]; Ft = [F[i] for i in te]
print(f"测试集 {len(te)} 张（去重后）  类别分布 " + str({LIGHT_LABELS[i]: int((yt == i).sum()) for i in range(4)}))
# 正确键：同一次渲染 = (seed, node, approach, t, 距离档)；不含灯位坐标
key = [f"{f['seed']}|{f['node']}|{f['approach']}|{f['t']}|{round(f['dist']/4)}" for f in Ft]
groups = defaultdict(list)
for j, k in enumerate(key): groups[k].append(j)
sizes = defaultdict(int)
for v in groups.values(): sizes[len(v)] += 1
print(f"组数 {len(groups)}  组大小分布 {dict(sorted(sizes.items()))}")
lit_ok = lit_n = cross = miss = alloff = fp = bad = 0
for k, js in groups.items():
    s = sorted(((1 - P[j, 3], j) for j in js), reverse=True)
    pick = s[0][1] if s[0][0] >= 0.5 else None
    litc = [j for j in js if yt[j] != 3]
    if litc:
        lit_n += 1
        if len(litc) != 1: bad += 1
        truth = yt[litc[0]]
        if pick is None: miss += 1
        elif int(P[pick].argmax()) == truth: lit_ok += 1
        else: cross += 1
    else:
        alloff += 1; fp += (pick is not None)
print(f"【正确的灯头级】亮灯组 {lit_n}:判对 {lit_ok} ({lit_ok/max(1,lit_n):.4f}) 跨色 {cross} 漏检 {miss} (组内亮灯数!=1 的异常组 {bad})")
print(f"              全灭组 {alloff}:误上色 {fp} ({fp/max(1,alloff):.3f})")
# 逐裁剪口径（去重后）
acc = float((P.argmax(1) == yt).mean()); lit = yt != 3
print(f"【逐裁剪·去重后】总准确率 {acc:.4f}  亮灯召回 {float((P[lit].argmax(1) == yt[lit]).mean()):.4f}")