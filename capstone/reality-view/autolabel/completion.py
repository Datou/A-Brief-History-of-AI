"""Short endpoint continuation gated by actual LiDAR support, never references."""
import numpy as np

from clip import apply_se2


def extend_supported(tracks, clip, poses, max_seconds=1.0):
    clouds = {}

    def cloud(f):
        if f not in clouds:
            p = clip.points(f)
            p = p[(p[:, 2] > .25) & (p[:, 2] < 4.5) & (p[:, 3] < 64), :3].copy()
            p[:, :2] = apply_se2(poses[f], p[:, :2])
            clouds[f] = p
        return clouds[f]

    for t in sorted(tracks, key=lambda t: -t['nobs']):
        if t['nobs'] < 8 or t['cls'] != 'vehicle':
            continue
        for leading in (True, False):
            count = min(5, len(t['frames']))
            sample = slice(0, count) if leading else slice(-count, None)
            xy = np.stack([t['x'][sample], t['y'][sample]], 1)
            velocity = np.median(np.diff(xy, axis=0), axis=0) * clip.hz if t['moving'] else np.zeros(2)
            speed = float(np.linalg.norm(velocity))
            if speed > 35:
                continue
            edge = 0 if leading else -1
            start = t['frames'][edge]
            origin = np.array([t['x'][edge], t['y'][edge]])
            yaw = t['yaw'][edge]; c, s = np.cos(yaw), np.sin(yaw)
            for step in range(1, int(max_seconds * clip.hz) + 1):
                f = start + (-step if leading else step)
                if f < 0 or f >= clip.n:
                    break
                pos = origin + velocity * ((f - start) / clip.hz)
                occupied = False
                for other in tracks:
                    if other is t or other['nobs'] < 8 or not other['frames'][0] <= f <= other['frames'][-1]:
                        continue
                    k = f - other['frames'][0]
                    dx, dy = pos - [other['x'][k], other['y'][k]]
                    a = other['yaw'][k]
                    if abs(dx * np.cos(a) + dy * np.sin(a)) < other['l'] / 2 and abs(-dx * np.sin(a) + dy * np.cos(a)) < other['w'] / 2:
                        occupied = True; break
                if occupied:
                    break
                p = cloud(f)
                dx, dy = p[:, 0] - pos[0], p[:, 1] - pos[1]
                u, v = dx * c + dy * s, -dx * s + dy * c
                keep = (abs(u) < t['l'] / 2 + .15) & (abs(v) < t['w'] / 2 + .15) & (p[:, 2] < t['h'] + .2)
                if keep.sum() < 24 or np.ptp(u[keep]) < .4 or np.ptp(v[keep]) < .15:
                    break
                values = dict(frames=f, x=float(pos[0]), y=float(pos[1]), yaw=float(yaw), speed=speed)
                for key, value in values.items():
                    if leading: t[key].insert(0, value)
                    else: t[key].append(value)
                t.setdefault('point_supported_frames', []).append(f)
    for t in tracks:
        if 'point_supported_frames' in t:
            t['point_supported_frames'].sort()
    return tracks
