"""地面视觉里程计：把前视/后视相机里的路面按标定 + 地面平面（自车系 z = 0）投成俯视图（IPM），
相邻两帧的俯视图做相位相关，得到帧间平移。

为什么需要：开阔路段（高速）激光雷达在前进方向几乎没有约束，CAN 车速又有约 1% 的比例误差
（19.5 m/s 时每秒 20 cm），位姿图估不准这个比例。路面上的车道虚线、路面纹理正好提供前进方向的约束。
真车上同样只用到相机、标定和地面平面。

返回每步 (i-1 -> i) 在第 i-1 帧自车系下的平移 (dx 右, dy 前) 与相关峰响应（质量）。
"""
import cv2
import numpy as np
from PIL import Image

RES = 0.04                                   # 俯视图分辨率（m/px）
SEARCH = 10                                  # 搜索半径（像素）= ±40 cm；CAN 帧间误差 p95 约 3 cm，足够
SIGN_X, SIGN_Y = 1.0, 1.0                    # 位移符号；用审计片段的真值校验
REGIONS = {0: (-3.5, 3.5, 4.0, 16.0),        # 前视：x 右 [-3.5, 3.5]，y 前 [4, 16]
           3: (-3.5, 3.5, -16.0, -4.0)}      # 后视


def _intr(cal):
    f = (cal["h"] / 2) / np.tan(np.radians(cal["fovY"]) / 2)
    return f, cal["w"] / 2, cal["h"] / 2


def _maps(cal, gx, gy):
    """俯视图网格（自车系地面点）-> 该相机像素坐标（cv2.remap 用的 map）。"""
    M = np.vstack([np.asarray(cal["c2e"]), [0, 0, 0, 1]])
    R, t = M[:3, :3], M[:3, 3]
    P = np.stack([gx, gy, np.zeros_like(gx)], -1) - t
    pc = P @ R                                   # e2c = Rᵀ (p - t)
    f, cx, cy = _intr(cal)
    z = np.maximum(pc[..., 2], 1e-3)
    u = (f * pc[..., 0] / z + cx).astype(np.float32)
    v = (f * pc[..., 1] / z + cy).astype(np.float32)
    bad = pc[..., 2] < 0.5
    u[bad] = -1; v[bad] = -1
    return u, v


def _gray(clip, i, k):
    return np.asarray(Image.open(clip.image_path(i, k)).convert("L"), np.float32) / 255.0


def ground_vo(clip, pred_rel):
    """pred_rel [n-1, 3]：CAN 预测的帧间相对位姿 (dx, dy, dyaw)（第 i-1 帧系）。
    返回 meas [n-1, 2]、resp [n-1]（相关峰响应，0-1，越大越可信；取前后视中较好的那路）。"""
    n = clip.n
    meas = np.full((n - 1, 2), np.nan)
    resp = np.zeros(n - 1)
    imgs = {}
    for k, (x0, x1, y0, y1) in REGIONS.items():
        xs = np.arange(x0, x1, RES) + RES / 2
        ys = np.arange(y1, y0, -RES) - RES / 2      # 行 0 = 最远/最前
        gx, gy = np.meshgrid(xs, ys)
        cal = clip.calib[k]
        u0, v0 = _maps(cal, gx, gy)
        win = cv2.createHanningWindow((gx.shape[1], gx.shape[0]), cv2.CV_32F)
        prev = None
        for i in range(n):
            img = imgs.get((i, k))
            if img is None:
                img = _gray(clip, i, k)
            if i == 0:
                prev = cv2.remap(img, u0, v0, cv2.INTER_LINEAR, borderValue=0)
                continue
            dx, dy, dth = pred_rel[i - 1]
            # 用 CAN 预测把第 i 帧的采样网格放到第 i-1 帧坐标里：网格点 g（i-1 系）在第 i 帧系的位置
            c, s = np.cos(dth), np.sin(dth)
            qx, qy = gx - dx, gy - dy
            ix, iy = c * qx + s * qy, -s * qx + c * qy
            u, v = _maps(cal, ix, iy)
            cur = cv2.remap(img, u, v, cv2.INTER_LINEAR, borderValue=0)
            valid = (u0 >= 0) & (u >= 0)
            if valid.mean() > 0.8:
                # 在 CAN 预测附近做小范围（±SEARCH 像素）归一化互相关，亚像素抛物线拟合。
                # 不用全局相位相关：路面纹理弱，全局峰容易锁到车道虚线的周期或噪声上（第一版误差约 2 m）。
                tpl = prev[SEARCH:-SEARCH, SEARCH:-SEARCH]
                cc = cv2.matchTemplate(cur, tpl, cv2.TM_CCOEFF_NORMED)
                _, r, _, (px, py) = cv2.minMaxLoc(cc)
                def sub(c_m, c_0, c_p):
                    den = c_m - 2 * c_0 + c_p
                    return 0.0 if abs(den) < 1e-9 else 0.5 * (c_m - c_p) / den
                ox = px + (sub(cc[py, px - 1], cc[py, px], cc[py, px + 1]) if 0 < px < cc.shape[1] - 1 else 0.0)
                oy = py + (sub(cc[py - 1, px], cc[py, px], cc[py + 1, px]) if 0 < py < cc.shape[0] - 1 else 0.0)
                sx, sy = ox - SEARCH, oy - SEARCH            # cur 中与 prev 中心块对齐的偏移（像素）
                edge = min(px, py, cc.shape[1] - 1 - px, cc.shape[0] - 1 - py) == 0
                if not edge:
                    # cur(g + s) = prev(g)：第 i 帧网格按预测放置后仍差 s 像素，即真实运动比预测多 -s（列 +x，行 -y）
                    cand = np.array([dx - sx * RES * SIGN_X, dy + sy * RES * SIGN_Y])
                    if r > resp[i - 1]:
                        meas[i - 1], resp[i - 1] = cand, r
            prev = cv2.remap(img, u0, v0, cv2.INTER_LINEAR, borderValue=0)
    return meas, resp
