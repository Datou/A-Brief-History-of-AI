# sweep-light-threshold.py — 回答"0.725 是不是太低"：那个数是**逐裁剪 4 类**准确率，分母里
# 2/3 是"未亮的灯位"，所以它主要在衡量"会不会把灭的看成亮的"，而不是"会不会把红灯看成绿灯"。
# 真正与安全相关的只有两类错误，这里按阈值网格把它们单独数出来。
#
#   ① 红灯 → 绿灯（或反向）：**跨色**错误。这个必须为 0。
#   ② 亮着但判成"判不出"：漏检。表现为面板画空心圈（保守），不是画错颜色。
#   ③ 三个灯位全灭却给出了颜色：在仿真里不存在（信号灯循环里永远有一盏亮），
#      但真车上有（断电/背面/坏灯）—— 它才是 0.725 那个数被拉低的原因。
import json, os, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from light_common import LIGHT_LABELS, LIGHT_CROP, load_light

idx = json.load(open(os.path.join(HERE, "data", "lights", "index.json")))
N, CROP, frames = idx["count"], idx["crop"], idx["frames"]
X = np.memmap(os.path.join(HERE, "data", "lights", "crops.bin"), dtype=np.uint8, mode="r", shape=(N, CROP, CROP, 3))
y = np.array([LIGHT_LABELS.index(f["label"]) for f in frames])
seed = np.array([f["seed"] for f in frames])
te = np.where(np.isin(seed, [9003, 9004, 9005, 9006]))[0]
x = torch.from_numpy(np.asarray(X[te]).astype(np.float32) / 255).permute(0, 3, 1, 2).contiguous()
net, _ = load_light(os.path.join(HERE, "model", "light.pt"), "cpu")
with torch.no_grad():
    P = []
    for i in range(0, x.shape[0], 512): P.append(net(x[i:i+512]).softmax(1))
    P = torch.cat(P).numpy()
yt = y[te]
key = np.array([f"{frames[i]['seed']}|{frames[i]['node']}|{frames[i]['t']}|{frames[i]['px']}|{frames[i]['py']}" for i in te])
groups = {}
for j, k in enumerate(key): groups.setdefault(k, []).append(j)

def evaluate(th, margin):
    cross = 0; miss = 0; okLit = 0; nLit = 0; alloff = 0; fp = 0; colored = 0
    for k, js in groups.items():
        lit = [j for j in js if yt[j] != 3]
        score = [(1 - P[j, 3], j) for j in js]
        score.sort(reverse=True)
        s0 = score[0][0]
        s1 = score[1][0] if len(score) > 1 else 0.0
        pick = score[0][1] if (s0 >= th and s0 - s1 >= margin) else None
        if lit:
            nLit += 1
            truth = yt[lit[0]]
            if pick is None: miss += 1; continue
            pred = int(P[pick].argmax())
            if pred == truth: okLit += 1
            else: cross += 1
            if pick is not None: colored += 1
        else:
            alloff += 1; fp += (pick is not None)
    return dict(th=th, margin=margin, nLit=nLit, crossColor=cross, missed=miss,
                litAcc=round(okLit / max(1, nLit), 4), allOff=alloff, allOffFP=fp,
                fpRate=round(fp / max(1, alloff), 4))

print(f"测试集 {len(te)} 张 / {len(groups)} 组（每组 = 同一次渲染里的三个灯位）")
print(f"{'阈值':>5s} {'间隔':>5s} | {'亮灯组':>6s} {'跨色错':>6s} {'漏检':>5s} {'亮灯判对':>8s} | {'全灭组':>6s} {'误上色':>6s} {'误报率':>7s}")
for th in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
    for mg in [0.0, 0.2]:
        r = evaluate(th, mg)
        print(f"{r['th']:5.2f} {r['margin']:5.2f} | {r['nLit']:6d} {r['crossColor']:6d} {r['missed']:5d} {r['litAcc']:8.4f} |"
              f" {r['allOff']:6d} {r['allOffFP']:6d} {r['fpRate']:7.3f}")