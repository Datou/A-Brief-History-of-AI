"""片段日志读取 + 平面位姿工具。只读 index.json / ranges.bin / images，不碰 _audit_labels.json。

坐标约定：
  自车系 E = (x=right, y=ahead, z=up)，右手系，偏航 yaw 绕 z 逆时针为正（左转为正）。
  片段世界系 W0 = 第 0 帧的自车系。位姿 T_i = (x, y, yaw)：把 E_i 中的点变到 W0。
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.join(HERE, ".."), os.path.join(HERE, "..", "..", "bev-poc")):
    if p not in sys.path:
        sys.path.insert(0, p)

from bev_common import decode_range, direction_table  # noqa: E402


class Clip:
    def __init__(self, d):
        self.dir = d
        with open(os.path.join(d, "index.json"), encoding="utf-8") as f:
            self.idx = json.load(f)
        self.lidar = self.idx["lidar"]
        self.nch, self.az = self.lidar["channels"], self.lidar["azimuths"]
        self.ranges = np.memmap(os.path.join(d, "ranges.bin"), dtype=np.uint16, mode="r").reshape(-1, self.nch, self.az)
        self.n = len(self.idx["frames"])
        assert self.ranges.shape[0] == self.n, (self.ranges.shape, self.n)
        self.tab = direction_table(self.lidar)
        self.hz = self.idx["hz"]
        self.calib = self.idx["calib"]

    def range_image(self, i):
        return np.asarray(self.ranges[i])

    def points(self, i):
        """[N,4] (right, ahead, up, dist)，自车系。"""
        return decode_range(self.range_image(i), self.tab, self.lidar, f32=True)

    def can(self):
        f = self.idx["frames"]
        return np.array([x["can"]["speed"] for x in f]), np.array([x["can"]["yawRate"] for x in f])

    def image_path(self, i, cam):
        return os.path.join(self.dir, self.idx["frames"][i]["imgs"][cam])


def se2(x, y, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, x], [s, c, y], [0, 0, 1]], np.float64)


def se2_params(M):
    return np.array([M[0, 2], M[1, 2], np.arctan2(M[1, 0], M[0, 0])])


def apply_se2(pose, pts_xy):
    c, s = np.cos(pose[2]), np.sin(pose[2])
    x, y = pts_xy[..., 0], pts_xy[..., 1]
    return np.stack([c * x - s * y + pose[0], s * x + c * y + pose[1]], -1)


def inv_apply_se2(pose, pts_xy):
    c, s = np.cos(pose[2]), np.sin(pose[2])
    x, y = pts_xy[..., 0] - pose[0], pts_xy[..., 1] - pose[1]
    return np.stack([c * x + s * y, -s * x + c * y], -1)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi
