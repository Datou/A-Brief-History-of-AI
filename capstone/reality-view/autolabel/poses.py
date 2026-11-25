"""自车位姿：CAN 里程计积分做初值，激光雷达 ICP 配准到滑动局部地图做修正。

真车上这一步对应"轮速 + IMU 先验 + 激光雷达里程计"。仿真世界是平的，所以只估 SE(2)：
ICP 跑 3D 点到平面（地面点约束俯仰/横滚，不让它乱漂），结果投影回 (x, y, yaw)。

exclude(i) 可选：返回第 i 帧要剔除的点掩码（第二轮用自动标注出的物体框剔除动态点）。
"""
import numpy as np
import open3d as o3d

from clip import apply_se2, se2, se2_params, wrap


def integrate_can(speed, yaw_rate, dt):
    """中点法积分，返回 [n,3] 位姿（W0 = 第 0 帧自车系）。"""
    n = len(speed)
    P = np.zeros((n, 3))
    for i in range(1, n):
        dyaw = yaw_rate[i] * dt
        ym = P[i - 1, 2] + dyaw / 2
        v = 0.5 * (speed[i - 1] + speed[i]) * dt
        P[i] = P[i - 1] + [-np.sin(ym) * v, np.cos(ym) * v, dyaw]   # 前进方向 = 自车 +y
    return P


def _cloud(xyz, voxel):
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz.astype(np.float64)))
    return pc.voxel_down_sample(voxel)


def _to_world3(pose, xyz):
    out = xyz.copy()
    out[:, :2] = apply_se2(pose, xyz[:, :2])
    return out


def lidar_odometry(clip, exclude=None, window=10, voxel=0.25, min_range=3.0, verbose=False):
    speed, yaw_rate = clip.can()
    dt = 1.0 / clip.hz
    can_poses = integrate_can(speed, yaw_rate, dt)
    poses = np.zeros_like(can_poses)
    fitness = np.zeros(len(poses))
    rmse = np.zeros(len(poses))
    history = []        # 最近 window 帧的世界系点（已降采样）
    est = o3d.pipelines.registration.TransformationEstimationPointToPlane(
        o3d.pipelines.registration.TukeyLoss(k=0.3))
    for i in range(clip.n):
        pts = clip.points(i)
        keep = pts[:, 3] > min_range
        if exclude is not None:
            keep &= ~exclude(i, pts)
        xyz = pts[keep, :3]
        if i == 0:
            poses[0] = 0
        else:
            # 初值：上一帧的估计位姿 ∘ CAN 相对运动
            rel = np.linalg.inv(se2(*can_poses[i - 1])) @ se2(*can_poses[i])
            init2 = se2(*poses[i - 1]) @ rel
            src = _cloud(xyz, voxel)
            # 法向量每帧只算一次（入历史时），这里直接拼接：比每帧对整个局部地图重算快一个数量级
            tgt = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.concatenate([h[0] for h in history])))
            tgt.normals = o3d.utility.Vector3dVector(np.concatenate([h[1] for h in history]))
            T = np.eye(4)
            T[:2, :2] = init2[:2, :2]
            T[:2, 3] = init2[:2, 2]
            for dist in (1.0, 0.4):
                r = o3d.pipelines.registration.registration_icp(
                    src, tgt, dist, T, est, o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=30))
                T = r.transformation
            fitness[i], rmse[i] = r.fitness, r.inlier_rmse
            yaw = np.arctan2(T[1, 0], T[0, 0])
            cand = np.array([T[0, 3], T[1, 3], yaw])
            # 防跑飞：ICP 结果离 CAN 预测太远（>1 m 或 >3°）就信 CAN
            pred = se2_params(init2)
            if fitness[i] < 0.3 or np.hypot(*(cand[:2] - pred[:2])) > 1.0 or abs(wrap(cand[2] - pred[2])) > np.radians(3):
                cand = pred
                fitness[i] = -1
            poses[i] = cand
        hc = _cloud(_to_world3(poses[i], xyz), voxel)
        hc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=1.0, max_nn=20))
        history.append((np.asarray(hc.points), np.asarray(hc.normals)))
        history = history[-window:]
        if verbose and i % 25 == 0:
            print(f"  pose {i}: {poses[i].round(3)} fit={fitness[i]:.2f}")
    return poses, can_poses, {"fitness": fitness, "rmse": rmse}
