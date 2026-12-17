"""自车位姿：CAN 里程计 + 多跨度激光雷达配准的位姿图优化（SE(2)）。

为什么不用逐帧 scan-to-map ICP（poses.py 的 lidar_odometry）：开阔路段（高速、小镇）两侧几乎没有立面，
点到面 ICP 在前进方向上退化（审计片段实测：最弱约束方向与前进方向夹角余弦 ≈ 1，信息量只有城市的 1/5），
逐帧沿路面滑，误差累积成纵向 3-6 m、横向 7-29 m；而 CAN 帧间步长很准（p95 ≈ 1.5 cm），误差是整段的系统偏差
（车速比例 ~1%、陀螺零偏 → 航向 2.5-5.5°）。两者互补：

  变量：每帧位姿 (x, y, yaw)（第 0 帧固定为原点）+ 车速比例误差 s + 陀螺零偏 b
  CAN 边（相邻帧）：前进距离 = v̄·dt·(1+s)，横向 ≈ 0（非完整约束），航向变化 = (ω − b)·dt
  ICP 边（间隔 1/3/10/20 帧）：配准得到的相对位姿，残差按该次配准自己的信息矩阵（点到面雅可比 JᵀJ）加权
    —— 退化方向信息小，自动让位给 CAN；长跨度边把 s、b 估出来，消掉 CAN 的整段漂移。
  鲁棒核：soft_l1，抵御个别错配（动态物体、错误收敛）。
"""
import numpy as np
import open3d as o3d
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from clip import wrap
from poses import integrate_can

SPANS = (1, 3, 10, 20)
SIG_PT = 0.05          # 点到面残差的标准差（m）
# 退化感知缩放：试过 LAMBDA_REF = 0.15（城市片段最弱方向约 0.18-0.22，高速约 0.035），高速没有改善、
# 小镇反而变差（ATE 7.4 -> 11.2 cm），所以关掉（取极小值 = 不缩放）。保留代码便于复现对照。
LAMBDA_REF = 1e-9
N_EFF = 50             # 每条 ICP 边的等效独立点数：相关误差让真实信息远少于点数，按 50 个独立点计
SIG_LON, SIG_LAT, SIG_YAW = 0.01, 0.02, 5e-4      # CAN 每步（0.1 s）的白噪声：前进、横向、航向
PRIOR_S, PRIOR_B = 0.02, 0.01                     # 比例误差、零偏（rad/s）的先验标准差


def rel(pa, pb):
    """pa⁻¹ ∘ pb：pb 在 pa 自车系下的 (dx, dy, dyaw)。支持批量 [...,3]。"""
    c, s = np.cos(pa[..., 2]), np.sin(pa[..., 2])
    dx, dy = pb[..., 0] - pa[..., 0], pb[..., 1] - pa[..., 1]
    return np.stack([c * dx + s * dy, -s * dx + c * dy, wrap(pb[..., 2] - pa[..., 2])], -1)


def _frame_cloud(clip, i, exclude, voxel, min_range):
    p = clip.points(i)
    keep = p[:, 3] > min_range
    if exclude is not None:
        keep &= ~exclude(i, p)
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(p[keep, :3].astype(np.float64))).voxel_down_sample(voxel)
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=1.0, max_nn=20))
    return pc


def _icp_edge(src, tgt, init_rel):
    """src（第 i 帧）配准到 tgt（第 j 帧）。返回 (相对位姿 rel(p_j, p_i), 3x3 信息矩阵, fitness)。"""
    c, s = np.cos(init_rel[2]), np.sin(init_rel[2])
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:2, 3] = init_rel[:2]
    est = o3d.pipelines.registration.TransformationEstimationPointToPlane(o3d.pipelines.registration.TukeyLoss(k=0.3))
    for d in (1.0, 0.4):
        r = o3d.pipelines.registration.registration_icp(src, tgt, d, T, est,
                                                        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=30))
        T = r.transformation
    corr = np.asarray(r.correspondence_set)
    if len(corr) < 50:
        return None, None, 0.0
    q = np.asarray(src.points)[corr[:, 0]] @ T[:3, :3].T            # 旋转后的源点（不含平移）
    n = np.asarray(tgt.normals)[corr[:, 1]]
    J = np.stack([n[:, 0], n[:, 1], -q[:, 1] * n[:, 0] + q[:, 0] * n[:, 1]], -1)
    Hn = J.T @ J / len(J)
    # 退化感知：某方向的归一化约束强度 λ 低于城市水平 LAMBDA_REF 时，该方向信息再乘 (λ/ref)²。
    # ICP 在退化方向上的误差不是随机噪声，而是系统性"滑动"，多条边会一起往同一个方向拉；不压低的话，
    # 高速片段 1 s 窗口内仍有 40-65 cm 的误差，CAN 准确的帧间步长被拉歪。
    w, V = np.linalg.eigh(Hn)
    w = w * np.minimum(1.0, (w / LAMBDA_REF) ** 2)
    H = (V * w) @ V.T * N_EFF / SIG_PT ** 2
    z = np.array([T[0, 3], T[1, 3], np.arctan2(T[1, 0], T[0, 0])])
    return z, H, r.fitness


def pose_graph(clip, exclude=None, voxel=0.4, min_range=3.0, init=None, verbose=False):
    speed, yaw_rate = clip.can()
    dt = 1.0 / clip.hz
    n = clip.n
    P0 = integrate_can(speed, yaw_rate, dt) if init is None else np.asarray(init, float)
    clouds = [_frame_cloud(clip, i, exclude, voxel, min_range) for i in range(n)]
    edges = []                                     # (i, j, z, L)：残差 = Lᵀ (rel(p_j, p_i) − z)
    for k in SPANS:
        for i in range(k, n):
            j = i - k
            z, H, fit = _icp_edge(clouds[i], clouds[j], rel(P0[j], P0[i]))
            if z is None or fit < 0.3:
                continue
            L = np.linalg.cholesky(H + 1e-6 * np.eye(3))
            edges.append((i, j, z, L))
    vb = (speed[:-1] + speed[1:]) / 2 * dt          # 每步 CAN 前进距离（未修正比例）
    wb = yaw_rate[1:] * dt                           # 每步 CAN 航向变化（未修正零偏）
    E_i = np.array([e[0] for e in edges]); E_j = np.array([e[1] for e in edges])
    E_z = np.array([e[2] for e in edges]); E_L = np.array([e[3] for e in edges])

    def unpack(x):
        P = np.zeros((n, 3))
        P[1:] = x[:3 * (n - 1)].reshape(n - 1, 3)
        return P, x[-2], x[-1]

    def residuals(x):
        P, s_, b_ = unpack(x)
        r_rel = rel(P[:-1], P[1:])
        dist = vb * (1 + s_)
        dyaw = wb - b_ * dt
        pred = np.stack([-np.sin(dyaw / 2) * dist, np.cos(dyaw / 2) * dist, dyaw], -1)
        e = r_rel - pred
        e[:, 2] = wrap(e[:, 2])
        can = (e / [SIG_LAT, SIG_LON, SIG_YAW]).ravel()
        if len(edges):
            ee = rel(P[E_j], P[E_i]) - E_z
            ee[:, 2] = wrap(ee[:, 2])
            icp = np.einsum("eab,ea->eb", E_L, ee).ravel()          # Lᵀ e
        else:
            icp = np.zeros(0)
        return np.concatenate([can, icp, [s_ / PRIOR_S, b_ / PRIOR_B]])

    nv = 3 * (n - 1) + 2
    nr = 3 * (n - 1) + 3 * len(edges) + 2
    S = lil_matrix((nr, nv), dtype=int)
    col = lambda f: [] if f == 0 else list(range(3 * (f - 1), 3 * f))
    for t in range(n - 1):
        for rr in range(3 * t, 3 * t + 3):
            for c_ in col(t) + col(t + 1) + [nv - 2, nv - 1]:
                S[rr, c_] = 1
    base = 3 * (n - 1)
    for e_, (i, j, _, _) in enumerate(edges):
        for rr in range(base + 3 * e_, base + 3 * e_ + 3):
            for c_ in col(i) + col(j):
                S[rr, c_] = 1
    S[nr - 2, nv - 2] = 1
    S[nr - 1, nv - 1] = 1
    x0 = np.concatenate([P0[1:].ravel(), [0.0, 0.0]])
    sol = least_squares(residuals, x0, jac_sparsity=S, loss="soft_l1", f_scale=3.0, x_scale="jac", max_nfev=200)
    P, s_, b_ = unpack(sol.x)
    info = {"edges": len(edges), "scale_err": float(s_), "gyro_bias_dps": float(np.degrees(b_)),
            "cost": float(sol.cost), "status": int(sol.status)}
    if verbose:
        print(f"  位姿图：{len(edges)} 条 ICP 边，比例误差 {s_ * 100:+.2f}%，陀螺零偏 {np.degrees(b_):+.3f}°/s", flush=True)
    return P, P0, info
