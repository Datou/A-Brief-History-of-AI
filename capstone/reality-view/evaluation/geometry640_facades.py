"""Conservative planar enclosure for upright static LiDAR clusters in the street frame."""
import cv2
import numpy as np
from geometry640_scene import F, transform


def envelopes(scans, poses):
    obs, samples = [], []
    for s, pose in zip(scans, poses):
        keep = s.surface[::2, ::2] & (s.height[::2, ::2] > 1.7)
        p = transform(s.unit[::2, ::2][keep]*s.range[::2, ::2][keep, None]+s.origin, pose)
        ok = (np.abs(p[:, :2]).max(1) < 70)
        obs.append(p[ok])
        samples.append(s.color[::2, ::2][keep][ok])
    pts, colors = np.concatenate(obs), np.concatenate(samples)
    grid = np.zeros((600, 600), np.uint8)
    x, y = np.round(pts[:, :2]*4+300).astype(int).T
    grid[y, x] = 1
    n, labels = cv2.connectedComponents(cv2.dilate(grid, np.ones((3,3), np.uint8)))
    ids = labels[y, x]
    result = []
    for i in range(1, n):
        mask = ids == i
        if mask.sum() < 150:
            continue
        p, rgb = pts[mask], colors[mask]
        lo, hi = np.percentile(p, [1, 99], axis=0)
        size = hi[:2]-lo[:2]
        if not 3.0 < max(size) < 27 or min(size) < 1.5 or hi[2] < 3.4:
            continue
        # At least two perpendicular wall observations, not a scattered canopy.
        edges = np.minimum(abs(p[:, :2]-lo[:2]), abs(p[:, :2]-hi[:2]))
        if (edges.min(1) < .45).mean() < .48 or min((edges < .45).sum(0)) < 35:
            continue
        # Extend heights up to the upper observed eave, avoiding isolated spikes.
        z = min(np.percentile(p[:, 2], 99.75), hi[2]+.55,
                np.percentile(p[:, 2], 92)+1.45)
        high = p[p[:, 2] > z*.78]
        # A chimney on a low building does not set the entire roof height.
        span = np.ptp(np.percentile(high[:, :2], [3, 97], axis=0), axis=0)
        if (span < .55*size).all():
            low = p[p[:,2] < z*.78]
            if len(low) < 80:
                continue
            z = np.percentile(low[:, 2], 96)
            lo[:2], hi[:2] = np.percentile(low[:, :2], [3,97], axis=0)
            if min(hi[:2]-lo[:2]) < 1.8:
                continue
        wall = np.median(rgb[p[:,2] <= np.median(p[:,2])],0)
        top = np.median(rgb[p[:, 2] > z*.8],0)
        result.append((lo[:2]+.16, hi[:2]-.16, z, wall, top))
    return result


def draw_envelopes(view, blocks):
    triangles, shades = [], []
    def quad(a,b,c,d,shade):
        triangles.extend([[a,b,c], [c,d,a]])
        shades.extend([[shade]*3, [shade]*3])
    for lo, hi, h, wall, top in blocks:
        x0, y0 = lo
        x1, y1 = hi
        # Hide the proxy just inside the measured faces. The z-buffer always
        # permits a nearer real surface to overwrite it.
        corners = np.array([[x0,y0],[x1,y0],[x1,y1],[x0,y1]])
        if np.all(view.origin[:2] > lo) and np.all(view.origin[:2] < hi):
            continue
        def v(j, z):
            return [*corners[j], z]
        eave = max(2.7, h-min(1.45, .15*min(hi-lo)))
        for i in range(4):
            shade = wall * (.93 if i % 2 else 1.)
            quad(v(i-1,.04), v(i,.04), v(i,eave), v(i-1,eave), shade)
            quad(v(i-1,eave), v(i,eave), v(i,eave+.14), v(i-1,eave+.14), top*.62)
        axis = int(np.argmin(hi-lo))
        roof = np.clip(.65*top+.35*wall, 20, 190)
        for j in range(8):
            def at(k, side):
                xy = lo.copy()
                xy[axis] += (hi[axis]-lo[axis])*k/8
                if side:
                    xy[1-axis] = hi[1-axis]
                return [*xy, eave+.14+(h-eave-.14)*np.sin(np.pi*k/8)]
            quad(at(j,0),at(j,1),at(j+1,1),at(j+1,0),roof*(.82+.22*np.sin(np.pi*j/8)))
            for side in (0,1):
                a, b = at(j,side), at(j+1,side)
                quad(a,b,[*b[:2],eave+.14],[*a[:2],eave+.14],wall*.88)
    if triangles:
        old = view.z.copy(), view.image.copy(), view.owner.copy()
        view.mesh(np.array(triangles,F), np.clip(shades,0,255), 8)
        # Protect the observed side of a facade if a box encloses a recess.
        keep = (view.owner == 8) & (old[2] == 7) & (old[0] < view.z+3.)
        for layer, saved in zip((view.z, view.image, view.owner), old):
            layer[keep] = saved[keep]
