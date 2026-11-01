# 自查分组键：灯头级判定的前提是"同一次渲染里的三个灯位分到一组"。
import json, os
from collections import Counter, defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
idx = json.load(open(os.path.join(HERE, "data", "lights", "index.json")))
frames = idx["frames"]
te = [f for f in frames if f["seed"] in (9003, 9004, 9005, 9006)]
print("测试集裁剪数 =", len(te))
for name, kf in [
    ("我用的键(含 px,py)", lambda f: f"{f['seed']}|{f['node']}|{f['t']}|{f['px']}|{f['py']}"),
    ("正确键(不含灯位坐标)", lambda f: f"{f['seed']}|{f['node']}|{f['approach']}|{f['t']}|{round(f['dist']/4)}"),
]:
    g = defaultdict(list)
    for f in te: g[kf(f)].append(f)
    sizes = Counter(len(v) for v in g.values())
    litPerGroup = Counter(sum(1 for x in v if x["label"] != "off") for v in g.values())
    print(f"\n{name}: 组数 {len(g)}  组大小分布 {dict(sorted(sizes.items()))}")
    print(f"   每组里'亮灯'张数分布 {dict(sorted(litPerGroup.items()))}")
    one = next(iter(g.values()))
    print("   一组示例:", [(x['label'], x['idx'], x['px'], x['py']) for x in one][:5])