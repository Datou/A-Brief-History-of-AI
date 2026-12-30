"""Native-resolution metric surfaces from the camera/LiDAR ring, aligned to current ego."""
import ctypes
from functools import lru_cache

import cv2
import numpy as np
from scipy.spatial import cKDTree

from geometry640_sensors import history, matrix, orbit_camera, rgb

H, W = 360, 640
F = np.float32


class View:
    def __init__(self, work, yaw, *, camera=None):
        pose, self.K, _ = orbit_camera(yaw) if camera is None else camera
        self.origin = pose[:3, 3]
        self.R = pose[:3, :3]
        y, x = np.mgrid[:H, :W].astype(F)
        self.rays = np.stack([(x+.5-W/2)/self.K[0, 0], (y+.5-H/2)/self.K[1, 1],
                              np.ones_like(x)], -1) @ self.R.T
        self.image = np.zeros((H, W, 3), np.uint8)
        self.z = np.full((H, W), 1e4, F)
        self.owner = np.zeros((H, W), np.uint8)
        self.draw = ctypes.CDLL(str(work / 'geometry640_raster.dll')).raster
        self.draw.restype = None
        self.draw.argtypes = [ctypes.c_int]*2 + [ctypes.c_void_p]*3 + [ctypes.c_int, ctypes.c_void_p,
                                                                     ctypes.c_int, ctypes.c_int]

    def project(self, points):
        p = (points - self.origin) @ self.R
        return (p @ self.K.T)[..., :2] / np.maximum(p[..., 2:], .01) - .5, p[..., 2]

    def mesh(self, points, colors, tag, valid=None):
        uv, z = self.project(points)
        rows, cols = points.shape[:2]
        if valid is None:
            cols = 0
        else:
            z = np.where(valid, z, -1.)
        arr = np.ascontiguousarray(np.concatenate([uv, z[..., None], colors], -1), F)
        self.draw(W, H, self.z.ctypes.data, self.image.ctypes.data, self.owner.ctypes.data,
                  tag, arr.ctypes.data, rows, cols)


def local(points, T):
    return (points - T[:3, 3]) @ T[:3, :3]


def transform(p, T):
    return p @ T[:3, :3].T + T[:3, 3]


def actors_at(stream, t):
    state = stream.state(t)
    T = np.linalg.inv(matrix(*state['pose']))
    return [dict(a, transform=T @ a['transform'], velocity=T[:2, :2] @ a['velocity'])
            for a in state['actors'] if a['last_seen'] == t]


@lru_cache(maxsize=4)
def ring_maps(cols, rows, focal):
    # Continuous coordinates for a co-located, level, 60-degree spaced camera ring.
    v, u = np.mgrid[:2*rows-1, :2*cols].astype(F)
    angle = u * (np.pi/cols)
    pitch = np.radians(-22.5 + v * (22.5/(rows-1)))
    unit = np.stack([np.sin(angle)*np.cos(pitch), np.cos(angle)*np.cos(pitch), np.sin(pitch)], -1)
    sector = np.floor(angle / (np.pi/3) + .5)
    dx = angle - sector * (np.pi/3)
    x = 239.5 + focal*np.tan(dx)
    y = 143.5 - focal*np.tan(pitch)/np.cos(dx)
    return unit, (sector.astype(int) % 6), x, y


class Scan:
    def __init__(self, stream, name, t, work, pretrained=True):
        clip = stream.clip
        self.t = t
        self.pose = matrix(*stream.state(t)['pose'])
        self.actors = actors_at(stream, t)
        self.origin = np.array([0, clip.lidar['mountAhead'], clip.lidar['mountHeight']], F)
        assert clip.lidar['verticalFovDeg'] == [-22.5, 22.5]
        assert all(np.allclose(np.array(c['c2e'])[:, 3], self.origin) and
                   c['yaw'] % 360 == j*60 and (c['w'], c['h']) == (480, 288)
                   for j, c in enumerate(clip.calib))
        unit, cam, x, y = ring_maps(clip.az, clip.nch, float(stream.K[0, 0]))
        self.unit = unit
        self.color = np.zeros(unit.shape, np.uint8)
        inverse = np.zeros(x.shape, F)
        maps = np.load(work / name / f'inverse-{t}.npy').astype(F) if pretrained else None
        for j in range(6):
            ids = np.flatnonzero(cam[0] == j)
            coords = (x[:, ids], y[:, ids])
            self.color[:, ids] = cv2.remap(rgb(clip, t, j), *coords, cv2.INTER_LINEAR,
                                            borderMode=cv2.BORDER_REPLICATE)
            if pretrained:
                inverse[:, ids] = cv2.remap(maps[j], *coords, cv2.INTER_LINEAR,
                                             borderMode=cv2.BORDER_REPLICATE)
        self.valid_rgb = (y >= 0) & (y <= 287)
        raw = clip.range_image(t).astype(F) * (clip.lidar['range']/65535)
        self.measured_range = raw
        measured = clip.tab.astype(F) * raw[..., None] + self.origin
        dynamic = np.zeros(raw.shape, np.uint8)
        for a in self.actors:
            p = local(measured, a['transform'])
            size = a['dims']
            near = (abs(p[..., 0]) < size[0]/2+.4) & (abs(p[..., 1]) < size[1]/2+.3)
            dynamic[near & (p[..., 2] > .13) & (p[..., 2] < size[2]+.45)] = 1
        static = (raw > 1) & (measured[..., 2] > .3) & (raw < 45) & (dynamic == 0)
        self.registration = measured[static][::5].copy()
        self.dynamic = cv2.resize(cv2.dilate(dynamic, np.ones((3, 3), np.uint8)),
                                  (x.shape[1], x.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
        self.range = self.complete(raw, inverse, pretrained)
        self.height = self.range*unit[..., 2]+self.origin[2]
        self.surface = (self.range > 1) & (self.height > .19) & ~self.dynamic & self.valid_rgb

    def complete(self, raw, inverse, pretrained):
        # Range is in metres. Estimate an inverse-range scale per camera from
        # LiDAR overlaps, then use the network as a local discontinuity guide.
        rows, cols = raw.shape
        v, u = np.mgrid[:2*rows-1, :2*cols].astype(F) * .5
        guide = np.zeros_like(inverse)
        if pretrained:
            angle = u * (2*np.pi/cols)
            dx = (angle + np.pi/6) % (np.pi/3) - np.pi/6
            relative = np.maximum(inverse, 0) * np.cos(dx) * np.sqrt(1-self.unit[..., 2]**2)
            for j in range(6):
                take = np.round(angle[0] / (np.pi/3)).astype(int) % 6 == j
                obs = relative[::2, ::2][:, take[::2]]
                d = raw[:, take[::2]]
                good = (d > 2) & (d < 45) & (obs > 5)
                if good.sum() < 64:
                    continue
                scale = np.median(d[good] * obs[good])
                guide[:, take] = relative[:, take] / scale
        # Fill between beams; weigh neighbours on the same side of a depth edge.
        acc, mass = np.zeros_like(v), np.zeros_like(v)
        near = np.zeros_like(v)
        for du, dv in ((0, 0), (1, 0), (0, 1), (1, 1)):
            xx = (u.astype(int)+du) % cols
            yy = (v.astype(int)+dv).clip(0, rows-1)
            d = raw[yy, xx]
            prior = guide[yy*2, xx*2]
            weight = (1-np.abs(u%1-du)) * (1-np.abs(v%1-dv)) * (d > 1)
            weight *= np.exp(-np.minimum(12, 14*abs(prior-guide)/(guide+.018)))
            acc += weight*d
            mass += weight
            near = np.maximum(near, weight)
        result = acc/np.maximum(mass, 1e-6)
        result[near < .004] = 0
        if pretrained:
            # Only extrapolate near lidar support, with a locally calibrated scale.
            known = (result > 1) & (guide > .008)
            blur = lambda x: cv2.GaussianBlur(x.astype(F), (15, 15), 3)
            support = blur(known)
            ratio = blur(known * result * guide) / np.maximum(support, 1e-5)
            fill = (result == 0) & (support > .16) & (guide > .014) & (ratio > .4) & (ratio < 2.5)
            result[fill] = ratio[fill] / guide[fill]
        return result

    def sample(self, vectors):
        x, y, z = np.moveaxis(vectors, -1, 0)
        horizontal = np.hypot(x, y)
        u = np.arctan2(x, y) * (self.range.shape[1]/(2*np.pi))
        v = (np.arctan2(z, horizontal) / (np.pi/4) + .5) * (self.range.shape[0]-1)
        return u.astype(F), v.astype(F)


def align(scan, now):
    # Correct the prefix CAN prior using static LiDAR only. Robust trimmed planar ICP.
    pose = np.linalg.inv(now.pose) @ scan.pose
    if scan.t == now.t or min(len(scan.registration), len(now.registration)) < 100:
        return pose
    tree = cKDTree(now.registration)
    for _ in range(10):
        p = transform(scan.registration, pose)
        dist, idx = tree.query(p, distance_upper_bound=.9)
        good = dist < .9
        if good.sum() < 100:
            break
        x, y = p[good, :2], now.registration[idx[good], :2]
        w = (1 / (.04 + dist[good]))[:, None]
        w /= w.sum()
        a, b = (w*x).sum(0), (w*y).sum(0)
        U, _, V = np.linalg.svd(((x-a)*w).T @ (y-b))
        R = V.T @ U.T
        if np.linalg.det(R) < 0:
            break
        delta = np.eye(4, dtype=F)
        delta[:2, :2], delta[:2, 3] = R, b-R@a
        pose = delta @ pose
    return pose


def background(view, scans, poses, interiors=()):
    now = scans[-1]
    rays = view.rays
    z = rays[..., 2]
    sky = np.median(now.color[-30:-15].reshape(-1, 3), axis=0)
    view.image[:] = sky
    # Plane-sweep sampling for the flat road. Reject foreground hits along
    # the source ray instead of copying a car's paint onto the road.
    depth = (view.origin[2]-.06) / np.maximum(-z, 1e-5)
    ground = z < -.001
    xyz = view.origin + depth[..., None]*rays
    best = np.zeros((H, W), F)
    for scan, pose in zip(scans[::-1], poses[::-1]):
        vec = local(xyz, pose) - scan.origin
        uf, v = scan.sample(vec)
        u = np.rint(uf).astype(int) % scan.range.shape[1]
        y = np.rint(v).astype(int).clip(0, scan.range.shape[0]-1)
        r = scan.range[y, u]
        length = np.linalg.norm(vec, axis=-1)
        valid = (v >= 0) & scan.valid_rgb[y, u] & ~scan.dynamic[y, u] & ground
        valid &= ((r >= length*.88) & (scan.height[y, u] < .22)) | ((r == 0) & (length > 70))
        score = 1 / (length + .25*(now.t-scan.t) + 1)
        use = valid & (score > best)
        texture = cv2.remap(scan.color, uf, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        view.image[use] = texture[use]
        best[use] = score[use]
    # Complete unseen road from the measured cross-lane color profile. Do
    # not stretch a foreground silhouette across a long unobserved strip.
    missing = (best == 0) & ground
    bins = np.clip(np.rint(xyz[..., 0]*5).astype(int), -100, 100) + 100
    profile = np.zeros((201, 3), F)
    seen = np.zeros(201, bool)
    samples = (best > 0) & (depth < 60)
    pix, key = view.image[samples], bins[samples]
    for i in np.unique(key):
        subset = pix[key == i]
        if len(subset) > 5:
            profile[i] = np.percentile(subset, 68, axis=0)
            seen[i] = True
    if seen.any():
        for j in range(3):
            profile[:, j] = np.interp(np.arange(201), np.where(seen)[0], profile[seen, j])
        # Suppress elongated vehicle-shadow streaks in unseen road pixels.
        inner = abs(np.arange(201)-100) < 20
        road = np.median(profile[inner], axis=0)
        profile[inner] = np.maximum(profile[inner], road*.94)
        profile = cv2.GaussianBlur(profile[None], (3,1), .68)[0]
        view.image[missing] = profile[bins[missing]]
    # Project the far direction band at finite distance. Keep it behind
    # near LiDAR hits. Skip rays hitting nearby objects.
    distant = view.origin + 100*rays - now.origin
    u, v = now.sample(distant)
    far_rgb = cv2.remap(now.color, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    far_r = cv2.remap(now.range, u, v, cv2.INTER_NEAREST, borderMode=cv2.BORDER_WRAP)
    far = (abs(z) < .08) & ((far_r == 0) | (far_r > 50)) & (depth > 60)
    view.image[far] = far_rgb[far]
    view.z[ground] = depth[ground]
    view.owner[ground] = 1
    for scan, pose in zip(scans, poses):
        points = transform(scan.unit * scan.range[..., None] + scan.origin, pose)
        valid = scan.surface.copy()
        # A virtual camera can be inside a building. The outside surfaces
        # facing the source cannot also serve as its unseen interior walls.
        for lo, hi, h, *_ in interiors:
            inside = (points[..., 0] >= lo[0]-.9) & (points[..., 0] <= hi[0]+.9)
            inside &= (points[..., 1] >= lo[1]-.9) & (points[..., 1] <= hi[1]+.9)
            valid &= ~(inside & (points[...,2] <= h+.9))
        view.mesh(points, scan.color, 7, valid)
    return missing


def build_scans(stream, name, frame, work, pretrained=True):
    scans = [Scan(stream, name, i, work, pretrained) for i in history(frame)]
    poses = [align(s, scans[-1]) for s in scans]
    return scans, poses
