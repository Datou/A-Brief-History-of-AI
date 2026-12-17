"""离线多目标跟踪 + 平滑（世界系 W0）。

在线部分：恒速预测 + 匈牙利匹配（中心距离门限），2 次命中出生、连续 5 帧未命中死亡。
离线部分（真车自动标注的关键优势：能看"未来"）：
  - 轨迹尺寸取各帧观测长宽的高分位数（雷达只看到可见面，单帧偏小），再夹到类别先验范围；
  - 中心重新定位：已知尺寸后，让框贴住"离传感器最近的那两条可见边"；
  - 位置做前后向平滑（Savitzky-Golay），缺帧线性插值；
  - 朝向：运动轨迹取平滑速度方向（同时消掉 mod π 歧义），静止轨迹取观测朝向的轴向均值；
  - 按总位移 / 最大速度分成 moving / static。
"""
import numpy as np
from collections import Counter
from scipy.optimize import linear_sum_assignment
from scipy.signal import savgol_filter

from clip import apply_se2, wrap

GATE = {"vehicle": 3.0, "motorcycle": 2.5, "pedestrian": 1.5}
SIZE_PRIOR = {  # (l_min, l_max, w_min, w_max)
    "vehicle": (3.6, 12.5, 1.6, 2.6),
    "motorcycle": (1.6, 2.4, 0.6, 1.0),
    "pedestrian": (0.4, 0.9, 0.4, 0.9),
}
TRACKING_REVISION = 'reliable-motion-heading-v1'


def to_world(dets_per_frame, poses):
    out = []
    for i, dets in enumerate(dets_per_frame):
        fr = []
        for d in dets:
            xy = apply_se2(poses[i], np.array([d["x"], d["y"]]))
            fr.append({**d, "wx": float(xy[0]), "wy": float(xy[1]), "wyaw": float(wrap(d["yaw"] + poses[i][2])), "frame": i})
        out.append(fr)
    return out


def associate(world_dets, dt):
    tracks, nid = [], 0
    for i, dets in enumerate(world_dets):
        alive = [t for t in tracks if t["miss"] < 5]
        # Semantics can change when only one face/part remains visible. Match
        # the physical motion first, then vote over the complete trajectory.
        for group in (("vehicle", "motorcycle", "pedestrian"),):
            D = [d for d in dets if d["cls"] in group]
            T = [t for t in alive if t["cls"] in group]
            cost = np.full((len(T), len(D)), 1e6)
            for a, t in enumerate(T):
                px, py = t["x"] + t["vx"] * dt * (t["miss"] + 1), t["y"] + t["vy"] * dt * (t["miss"] + 1)
                for b, d in enumerate(D):
                    dist = np.hypot(d["wx"] - px, d["wy"] - py)
                    same = d['cls'] == t['cls']
                    if not same and 'vehicle' in (d['cls'], t['cls']):
                        strong_car = sum(o['l'] > 3.0 and o['w'] > 1.0 for o in t['obs']) >= 3
                        strong_person = sum(o.get('class_evidence') == 'upright-body' for o in t['obs']) >= 3
                        if (strong_car and d.get('class_evidence') in ('upright-body', 'low-chassis')) or (strong_person and d['cls'] == 'vehicle'):
                            continue
                    gate = GATE[t['cls']] if same else min(GATE[t['cls']], GATE[d['cls']])
                    if dist < gate:
                        cost[a, b] = dist + (0 if same else .5)
            used = set()
            if T and D:
                ra, cb = linear_sum_assignment(cost)
                for a, b in zip(ra, cb):
                    if cost[a, b] >= 1e6:
                        continue
                    t, d = T[a], D[b]
                    gap = (t["miss"] + 1) * dt
                    nvx, nvy = (d["wx"] - t["x"]) / gap, (d["wy"] - t["y"]) / gap
                    t["vx"], t["vy"] = 0.6 * t["vx"] + 0.4 * nvx, 0.6 * t["vy"] + 0.4 * nvy
                    t["x"], t["y"], t["miss"] = d["wx"], d["wy"], 0
                    t["obs"].append(d)
                    used.add(b)
            for t in T:
                if t["obs"][-1]["frame"] != i:
                    t["miss"] += 1
            for b, d in enumerate(D):
                if b not in used:
                    tracks.append({"id": nid, "cls": d['cls'], "x": d["wx"], "y": d["wy"], "vx": 0.0, "vy": 0.0, "miss": 0, "obs": [d]})
                    nid += 1
        alive_ids = {t['id'] for t in alive}
        for t in tracks:
            if t['id'] not in alive_ids and t['obs'][-1]['frame'] != i:
                t["miss"] += 1
    result = [t for t in tracks if len(t["obs"]) >= 3]
    for t in result:
        evidence = Counter(o.get('class_evidence', 'semantic') for o in t['obs'])
        if evidence['low-chassis'] >= 3:
            t['cls'] = 'motorcycle'
        elif evidence['upright-body'] >= 3:
            t['cls'] = 'pedestrian'
        else:
            t['cls'] = Counter(o['cls'] for o in t['obs']).most_common(1)[0][0]
        t['class_evidence'] = dict(evidence)
    return result


def _axial_mean(angles):
    """mod π 的方向均值（倍角法）。"""
    return 0.5 * np.arctan2(np.sin(2 * angles).mean(), np.cos(2 * angles).mean())


def motion_heading(frames, vx, vy, min_speed=1.0):
    """Unwrap reliable motion only; stopped velocity noise must not add turns.

    Keep genuine moving turns and the shortest crossing of +/-pi. A stationary
    segment supplies no motion direction; interpolate between reliable neighbors.
    Callers without reliable motion must use the geometry/static path instead.
    """
    reliable = np.hypot(vx, vy) >= min_speed
    if not reliable.any():
        raise ValueError('No reliable velocity direction')
    direction = np.unwrap(np.arctan2(vy[reliable], vx[reliable]))
    return np.interp(frames, frames[reliable], direction)


def refine(tracks, poses, n_frames, dt, mount_ahead):
    out = []
    for t in tracks:
        cls, obs = t["cls"], t["obs"]
        l0, l1, w0, w1 = SIZE_PRIOR[cls]
        L = float(np.clip(np.percentile([o["l"] for o in obs], 85), l0, l1))
        W = float(np.clip(np.percentile([o["w"] for o in obs], 85), w0, w1))
        H = float(np.percentile([o["h"] for o in obs], 90))
        fr = np.array([o["frame"] for o in obs])
        xy = np.array([[o["wx"], o["wy"]] for o in obs])
        f_all = np.arange(fr.min(), fr.max() + 1)
        X = np.interp(f_all, fr, xy[:, 0])
        Y = np.interp(f_all, fr, xy[:, 1])
        if len(f_all) >= 7:
            win = min(len(f_all) - (1 - len(f_all) % 2), 9)
            X, Y = savgol_filter(X, win, 2), savgol_filter(Y, win, 2)
        vx, vy = np.gradient(X, dt), np.gradient(Y, dt)
        sp = np.hypot(vx, vy)
        disp = np.hypot(X[-1] - X[0], Y[-1] - Y[0])
        obs_yaw = np.array([o["wyaw"] for o in obs])
        # A vehicle's short visible face may be its width, not its length.
        # Views longer than the width prior provide an unambiguous long axis.
        long_views = np.array([o['l'] > w1 + .4 for o in obs])
        # 运动判定：位移够大，且（车类）速度方向与车身长轴一致。
        # 静态杂波（楼角团块）随自车视角变化"滑动"，位移可以有几米，但方向和长轴无关；真车只沿车身方向走。
        fast = sp > 1.0
        if cls == "pedestrian":
            moving = bool(disp > 2.0 and fast.mean() > 0.3)
        else:
            vel_dir = np.arctan2(vy, vx)
            yaw_at = np.interp(f_all, fr, np.unwrap(2 * obs_yaw)) / 2
            align = np.abs(np.cos(vel_dir - yaw_at))
            aligned = (align > 0.85)[fast].mean() if fast.any() else 0.0
            moving = bool(disp > 3.0 and fast.mean() > 0.3 and aligned > 0.7)
        if moving:
            yaw = motion_heading(f_all, vx, vy)
            if cls == 'vehicle' and long_views.sum() >= 3:
                # A stopped vehicle's visible centroid can slide sideways as
                # occlusion changes. That is not evidence that it rotated.
                axis = np.interp(f_all, fr[long_views], np.unwrap(2 * obs_yaw[long_views])) / 2
                along = vx * np.cos(axis) + vy * np.sin(axis)
                sign = np.median(along[fast]) if fast.any() else 1.
                direction = axis + (np.pi if sign < 0 else 0)
                # With directly observed long sides, geometry is a better yaw
                # measurement than velocity of an occlusion-dependent centroid.
                yaw = direction
            if len(yaw) >= 7:
                yaw = savgol_filter(yaw, min(len(yaw) - (1 - len(yaw) % 2), 9), 2)
            # 运动方向是物体"前进方向"；检测框 yaw 是长轴方向，二者一致（mod π），所以直接用运动方向
        else:
            reliable_yaw = obs_yaw[long_views] if cls == 'vehicle' and long_views.sum() >= 3 else obs_yaw
            yaw = np.full(len(f_all), _axial_mean(reliable_yaw))
        # 贴边重定位：按传感器位置决定可见边，用轨迹尺寸把中心推回去
        cx, cy = X.copy(), Y.copy()
        by_frame = {o["frame"]: o for o in obs}
        for k, f in enumerate(f_all):
            o = by_frame.get(int(f))
            if o is None:
                continue
            if cls == 'vehicle' and o.get('npts', 32) < 32:
                continue  # A sparse fragment does not establish which full-body face was seen.
            sensor = apply_se2(poses[f], np.array([0.0, mount_ahead]))
            c, s = np.cos(yaw[k]), np.sin(yaw[k])
            ax_u, ax_v = np.array([c, s]), np.array([-s, c])
            # 观测框在轨迹朝向下的投影范围（用观测框四角近似可见点范围）
            oc, os_ = np.cos(o["wyaw"]), np.sin(o["wyaw"])
            corners = np.array([[o["wx"], o["wy"]]]) + np.array([[a * o["l"] / 2 * oc - b * o["w"] / 2 * os_,
                                                                   a * o["l"] / 2 * os_ + b * o["w"] / 2 * oc]
                                                                  for a in (-1, 1) for b in (-1, 1)])
            for ax, size, slot in ((ax_u, L, 0), (ax_v, W, 1)):
                sight = sensor - np.array([X[k], Y[k]])
                if abs(sight @ ax) < .5 * np.linalg.norm(sight):
                    continue  # Grazing views do not establish the nearest face on this axis.
                pu = corners @ ax
                su = sensor @ ax
                lo, hi = pu.min(), pu.max()
                if hi - lo >= size * 0.9:
                    continue          # 这个方向已经看全了，不挪
                center = lo + size / 2 if abs(lo - su) < abs(hi - su) else hi - size / 2
                cur = np.array([cx[k], cy[k]]) @ ax
                shift = (center - cur) * ax
                cx[k] += shift[0]
                cy[k] += shift[1]
        out.append({"id": t["id"], "cls": cls, "moving": moving, "l": L, "w": W, "h": H,
                    "frames": f_all.tolist(), "x": cx.round(3).tolist(), "y": cy.round(3).tolist(),
                    "yaw": wrap(yaw).round(4).tolist(), "speed": sp.round(2).tolist(), "nobs": len(obs),
                    "weak_geometry_frames": [int(o['frame']) for o in obs if cls == 'vehicle' and o.get('npts', 32) < 32],
                    "observed_frames": fr.tolist(), "class_evidence": t.get('class_evidence', {})})
    return out


def absorb_parts(tracks, observations=None):
    """Absorb co-moving wheel/body fragments contained inside a larger car.

    This only changes ownership: the parent box is expanded to keep the part's
    support. Adjacent motorcycles are outside the car's interior and retained.
    """
    removed = set()
    parents = [t for t in tracks if t['cls'] == 'vehicle' and t['nobs'] >= 8]
    for child in tracks:
        if child['cls'] != 'motorcycle' or child['nobs'] < 3:
            continue
        for parent in sorted(parents, key=lambda t: -t['nobs']):
            if child['h'] > parent['h'] + .3:
                continue
            if child['frames'][0] < parent['frames'][0] or child['frames'][-1] > parent['frames'][-1]:
                continue
            common = sorted(set(child['observed_frames']) & set(parent['frames']))
            if len(common) < 3:
                continue
            measured = {o['frame']: o for o in (observations or {}).get(child['id'], [])}
            offsets, inside = [], []
            for f in common:
                i, j = f - parent['frames'][0], f - child['frames'][0]
                a = parent['yaw'][i]; c, s = np.cos(a), np.sin(a)
                o = measured.get(f)
                x, y = (o['wx'], o['wy']) if o else (child['x'][j], child['y'][j])
                dx, dy = x - parent['x'][i], y - parent['y'][i]
                u, v = dx * c + dy * s, -dx * s + dy * c
                offsets.append([u, v])
                inside.append(abs(u) < parent['l'] / 2 - .1 and abs(v) < parent['w'] / 2 - .1)
            spread = np.ptp(np.percentile(offsets, [25, 75], axis=0), axis=0)
            if np.mean(inside) < .8 or np.any(spread > .25 * np.array([parent['l'], parent['w']])):
                continue
            # Keep all points previously assigned to the contained component.
            max_l, max_w = parent['l'], parent['w']
            for f, (u, v) in zip(common, offsets):
                i, j = f - parent['frames'][0], f - child['frames'][0]
                o = measured.get(f)
                a = parent['yaw'][i]; ca = (o['wyaw'] if o else child['yaw'][j]) - a
                length, width = (o['l'], o['w']) if o else (child['l'], child['w'])
                max_l = max(max_l, 2 * abs(u) + abs(np.cos(ca)) * length + abs(np.sin(ca)) * width)
                max_w = max(max_w, 2 * abs(v) + abs(np.sin(ca)) * length + abs(np.cos(ca)) * width)
            if max_l > SIZE_PRIOR['vehicle'][1] or max_w > SIZE_PRIOR['vehicle'][3]:
                continue
            parent['l'], parent['w'] = max_l, max_w
            parent.setdefault('absorbed_parts', []).append(child['id'])
            removed.add(child['id'])
            break
    return [t for t in tracks if t['id'] not in removed]


def build_tracks(dets, poses, dt, mount_ahead):
    raw = associate(to_world(dets, poses), dt)
    return absorb_parts(refine(raw, poses, len(poses), dt, mount_ahead), {t['id']: t['obs'] for t in raw})


def link_tracks(tracks, max_gap=15, max_dist=3.0):
    """把首尾相接的同类轨迹拼成一条（离线才能做：要看见后面那段）。

    典型断裂："排队等灯 -> 开走"。停着的那段被判成静止、开走的那段是运动，于是停着那段的点
    留在静态背景里，教师重建出一个"车开走后还留在原地"的鬼影。拼接后整条轨迹按总位移重新判运动。
    拼接条件：前段结束到后段开始 1..max_gap 帧，端点距离 < max_dist；间隙线性插值。"""
    tracks = [dict(t) for t in tracks]
    changed = True
    while changed:
        changed = False
        best = None
        for a in tracks:
            for b in tracks:
                if a is b or a["cls"] != b["cls"]:
                    continue
                gap = b["frames"][0] - a["frames"][-1]
                if not (1 <= gap <= max_gap):
                    continue
                d = np.hypot(b["x"][0] - a["x"][-1], b["y"][0] - a["y"][-1])
                if d < max_dist and (best is None or d < best[0]):
                    best = (d, a, b)
        if best is None:
            break
        _, a, b = best
        gap = b["frames"][0] - a["frames"][-1]
        yb = np.array(b["yaw"], float)
        ya = np.array(a["yaw"], float)
        # 静止段的朝向只确定到 mod π：对齐到相邻那段
        if not a["moving"] and abs(wrap(ya[-1] - yb[0])) > np.pi / 2:
            ya = wrap(ya + np.pi)
        if not b["moving"] and abs(wrap(yb[0] - ya[-1])) > np.pi / 2:
            yb = wrap(yb + np.pi)
        f = np.arange(1, gap) / gap
        gx = a["x"][-1] + (b["x"][0] - a["x"][-1]) * f
        gy = a["y"][-1] + (b["y"][0] - a["y"][-1]) * f
        gyaw = ya[-1] + wrap(yb[0] - ya[-1]) * f
        m = {**a,
             "observed_frames": sorted(set(a.get('observed_frames', a['frames'])) | set(b.get('observed_frames', b['frames']))),
             "class_evidence": dict(Counter(a.get('class_evidence', {})) + Counter(b.get('class_evidence', {}))),
             "frames": list(range(a["frames"][0], b["frames"][-1] + 1)),
             "x": list(a["x"]) + gx.tolist() + list(b["x"]),
             "y": list(a["y"]) + gy.tolist() + list(b["y"]),
             "yaw": wrap(np.concatenate([ya, gyaw, yb])).tolist(),
             "speed": list(a["speed"]) + [0.0] * (gap - 1) + list(b["speed"]),
             "l": max(a["l"], b["l"]), "w": max(a["w"], b["w"]), "h": max(a["h"], b["h"]),
             "nobs": a["nobs"] + b["nobs"], "linked": a.get("linked", [a["id"]]) + b.get("linked", [b["id"]])}
        X, Y = np.array(m["x"]), np.array(m["y"])
        disp = np.hypot(X - X[0], Y - Y[0]).max()
        m["moving"] = bool((a["moving"] or b["moving"]) and disp > 3.0)
        tracks = [t for t in tracks if t is not a and t is not b] + [m]
        changed = True
    return tracks


def moving_tracks(autolabel, promote_short=False, min_frames=3, min_speed=1.0, class_aware=False):
    """下游（教师、学生掩码、评测）统一的入口：先拼接断裂轨迹，再取运动的。

    promote_short=True 时，把 run.py 里因为"帧数 < 8"被降级的短轨迹**重新提升**为运动物体。
    为什么需要：run.py 的门限是按"静态/运动二分类"调的，但教师这边短命物体只要有 3 帧、
    确实在动，就该给它一个刚体去拟合 —— 否则它的像素只能被"编"成半空的一团高斯（实测置信度
    p90 0.978，会以接近满权重进学生的监督）。不去改 run.py 是为了让位姿/检测结果保持不变，
    A/B 时只差"动态物体怎么处理"这一个变量。

    class_aware=True：run.py 只对 vehicle 打 demoted 标记，行人/摩托的 demoted 全是 None，
    旧判据要求 demoted=True，实测把 7 条行人（maxspeed 0.61~2.68 m/s）和 6 条摩托
    （1.38~22.09 m/s）全部挡在刚体路径外，画面里根本没有它们。按类别给更低的速度门限
    并去掉 demoted 要求；vehicle 仍走原判据，避免把静止杂波拉进来。
    """
    out = []
    for t in link_tracks(autolabel["tracks"]):
        cls = t.get("cls", "vehicle")
        mv = bool(t["moving"])
        if class_aware and promote_short and cls in ("pedestrian", "motorcycle"):
            mf, ms = (3, 0.4) if cls == "pedestrian" else (3, 1.0)
            if not mv and len(t["frames"]) >= mf and max(t.get("speed") or [0.0]) > ms:
                mv = True
        elif not mv and promote_short and len(t["frames"]) >= min_frames:
            sp = t.get("speed") or [0.0]
            if t.get("demoted") and max(sp) > min_speed:
                mv = True
        if mv:
            out.append(t)
    return out


def boxes_at(tracks, frame):
    """某帧所有轨迹框（世界系）：[(track, x, y, yaw)]。"""
    res = []
    for t in tracks:
        if t["frames"][0] <= frame <= t["frames"][-1]:
            k = frame - t["frames"][0]
            res.append((t, t["x"][k], t["y"][k], t["yaw"][k]))
    return res


def points_in_boxes(pts_xy_world, z, boxes, margin=0.3):
    """世界系点是否落在任一框内（框高 + margin）。"""
    m = np.zeros(len(pts_xy_world), bool)
    for t, x, y, yaw in boxes:
        c, s = np.cos(yaw), np.sin(yaw)
        dx, dy = pts_xy_world[:, 0] - x, pts_xy_world[:, 1] - y
        u, v = dx * c + dy * s, -dx * s + dy * c
        m |= (np.abs(u) < t["l"] / 2 + margin) & (np.abs(v) < t["w"] / 2 + margin) & (z < t["h"] + margin)
    return m
