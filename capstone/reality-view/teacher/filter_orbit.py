"""扩散训练集（GS 教师 orbit 伪真值）止损筛选：按俯角 + 平均置信度剔除高俯角外推画面。

依据（te-9511-city，450 个 orbit 视角）：
  el 0-25 / 25-45 / 45-60 / 60-80 的 mean_conf = 0.668 / 0.575 / 0.426 / 0.290，
  52.4% 视角 mean_conf<0.5；按 el 分层的 4x3 视觉盲评确认画质随俯角单调恶化，
  高俯角画面出现黑色破碎高斯、淡紫/绿晕染、黄橙碎片，且 conf 高不等于外观正确。

默认**不改动原 orbit.json**：只输出筛选清单与对照预览图，
要落地时把 --write 指向新的 json 并在 student 侧切换数据源。

2026-11-28 追加：可加「屏幕空间放大率」联合门（§12.3 预注册验证通过）。
先用 score_orbit.py 给每个视角打 frac_M_gt_3，再用 --scores 读进来、--max-m3 设阈值。
放大率抓的是「低俯角 + 贴脸近距」这类 conf / el 都抓不到的欠重建（朋友第 ④ 点），
与 conf 的 Spearman 仅 -0.271、与 el 仅 -0.114，是正交信息。默认关闭，旧行为不变。
"""
import argparse
import json
import os
import random

from PIL import Image, ImageDraw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--max-el", type=float, default=35.0)
    ap.add_argument("--min-conf", type=float, default=0.5)
    ap.add_argument("--write", default=None, help="另存筛选后的 orbit.json（默认不改原文件）")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=None)
    ap.add_argument("--scores", default=None,
                    help="score_orbit.py 产出的 orbit_m_scored.json；给了才启用放大率联合门")
    ap.add_argument("--max-m3", type=float, default=None,
                    help="frac(M>3) 上限，例如 0.05；需配合 --scores，默认不启用")
    a = ap.parse_args()
    src = os.path.join(a.clip, "teacher", "orbit.json")
    d = json.load(open(src, encoding="utf-8"))
    views = d["views"]
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if a.scores is None and a.max_m3 is not None:
        a.scores = os.path.join(base, "out", "check", "orbit_m_scored.json")
    f3 = {}
    if a.scores:
        with open(a.scores, encoding="utf-8") as f:
            sc = json.load(f)
        if os.path.basename(a.clip) != sc.get("clip"):
            print(f"警告：scores 来自片段 {sc.get('clip')}，当前片段 {os.path.basename(a.clip)}", flush=True)
        f3 = {s["img"]: s["frac_M_gt_3"] for s in sc["scores"]}
        miss = sum(v["img"] not in f3 for v in views)
        print(f"放大率分：{len(f3)} 条，当前 orbit 缺 {miss} 条（缺失视为不触发放大率门）", flush=True)
        if a.max_m3 is None:
            # 0.20 是保守值：旧门 129 -> 118，额外剔掉的 11 张视觉确认更差。
            # 0.05 -> 94，但三行对照里第二行出现明显「和 KEEP 一样干净」的误剔，别默认用。
            a.max_m3 = 0.20
    for v in views:
        v["frac_M_gt_3"] = f3.get(v["img"])
    old = lambda v: v["el"] <= a.max_el and v["mean_conf"] >= a.min_conf
    keep_old = [v for v in views if old(v)]
    joint = lambda v: old(v) and (a.max_m3 is None or (v["frac_M_gt_3"] or 0.0) <= a.max_m3)
    keep = [v for v in views if joint(v)]
    drop = [v for v in views if not joint(v)]
    drop_m_only = [v for v in keep_old if not joint(v)]
    out = a.out or os.path.join(base, "out", "check", "orbit_filter.jpg")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    print(f"旧门 el<={a.max_el} & conf>={a.min_conf}: 保留 {len(keep_old)}/{len(views)}", flush=True)
    gate = f"联合门（+ frac(M>3)<={a.max_m3}）" if a.max_m3 is not None else "判据"
    print(f"{gate}: 保留 {len(keep)} ({len(keep)/len(views)*100:.1f}%)，"
          f"其中被放大率门额外剔除 {len(drop_m_only)}", flush=True)
    if keep:
        print(f"保留视角 mean_conf 均值 {sum(v['mean_conf'] for v in keep)/len(keep):.3f}"
              f"（全体 {sum(v['mean_conf'] for v in views)/len(views):.3f}）", flush=True)
    # 两行（或三行）对照；启用放大率门时多一行「只被放大率门剔掉」的样本，用来看它是否真的更差
    rng = random.Random(a.seed)
    W, H = 320, 187
    n = 6
    rows = [("KEEP", keep, (120, 255, 120))]
    if drop_m_only:
        rows.append(("DROP by M only", drop_m_only, (255, 190, 60)))
    rows.append(("DROP", [v for v in drop if v not in drop_m_only], (255, 90, 90)))
    cv = Image.new("RGB", (W * n, (H + 24) * len(rows)), (18, 18, 18))
    dr = ImageDraw.Draw(cv)
    for row, (title, pool, col) in enumerate(rows):
        pick = rng.sample(pool, min(n, len(pool)))
        for c, v in enumerate(pick):
            im = Image.open(os.path.join(a.clip, v["img"])).convert("RGB").resize((W, H))
            x, y = c * W, row * (H + 24)
            m3 = v["frac_M_gt_3"]
            dr.text((x + 5, y + 4), f"{title} el={v['el']} conf={v['mean_conf']}"
                    + (f" M3={m3:.2f}" if m3 is not None else ""), fill=col)
            cv.paste(im, (x, y + 24))
    cv.save(out, quality=92)
    rep = {"clip": os.path.basename(a.clip), "n_total": len(views),
           "n_keep": len(keep), "n_drop": len(drop), "n_keep_old_gate": len(keep_old),
           "n_drop_by_m_only": len(drop_m_only),
           "max_el": a.max_el, "min_conf": a.min_conf, "max_m3": a.max_m3,
           "scores": a.scores,
           "keep_frames": [v["img"] for v in keep], "image": out}
    with open(out.replace(".jpg", ".json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    if a.write:
        json.dump({"note": "俯角/置信度/屏幕放大率联合筛选后的 GS 教师轨道视角伪真值",
                   "filter": {"max_el": a.max_el, "min_conf": a.min_conf, "max_m3": a.max_m3},
                   "views": keep}, open(a.write, "w", encoding="utf-8"))
        print("saved filtered json", a.write, flush=True)
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()
