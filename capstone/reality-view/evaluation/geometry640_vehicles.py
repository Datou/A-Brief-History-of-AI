"""Estimate a parametric closed body per LiDAR track, without simulator assets."""
import numpy as np
import cv2
from geometry640_scene import F, local, transform


def paint_color(samples):
    # Prefer repeated chromatic paint patches to tires, windscreen and tiny lights.
    colors = np.concatenate(samples, 0).astype(F)
    value = colors.max(1)
    chroma = value - colors.min(1)
    paint = (value > 48) & (chroma > .34*value) & (chroma > 30)
    if paint.sum() >= max(12, .12*len(colors)):
        colors = colors[paint]
    elif np.percentile(value, 75) > 160:
        colors = colors[(value >= np.percentile(value, 68)) & (chroma < .24*value)]
        if not len(colors):
            colors = np.concatenate(samples, 0).astype(F)[value > 160]
    elif (value > 48).mean() > .35:
        colors = colors[value > 48]
    # Recover very dark enamel in shadow when several pixels have the
    # same hue. Exclude isolated lamps and allow highlights on the bonnet.
    if np.percentile(colors.max(1), 75) < 80:
        r, g, b = colors.T
        red = (r > 32) & (r > 1.35*g) & (r > 1.2*b) & (r < 108)
        if red.mean() > .08:
            return np.percentile(colors[red], 80, axis=0).clip(18, 220)
    bins = (colors // 32).astype(int) @ [64, 8, 1]
    frequent = np.bincount(bins).argmax()
    cluster = colors[bins == frequent]
    return np.median(cluster, axis=0).clip(28, 240)


def fit_bodies(scans):
    current = scans[-1]
    candidates = sorted(current.actors, key=lambda a: -np.prod(a['dims']))
    bodies = []
    for actor in candidates:
        if actor['kind'] not in (2, 3):
            continue
        T = actor['transform'].copy()
        direction = T[:2, 0]
        vel = actor['velocity']
        if (vel @ direction < 0 if np.linalg.norm(vel) > .8 else direction[1] < 0):
            T[:2, :2] *= -1
        L, W, H = actor['dims'].copy()
        duplicate = next((b for b in bodies if
                          np.all(np.abs(local(T[:3, 3], b['T'])[:2]) <
                                 np.array(b['size'][:2]) * [.70, .65])), None)
        if duplicate is not None:
            # A second near-face detection can cover the projecting bumper of
            # the same car. Keep its nearer end when the axes agree.
            d = local(T[:3,3], duplicate['T'])
            if abs(T[:2,0] @ duplicate['T'][:2,0]) > .96 and abs(d[1]) < .5:
                tip = d[0]+np.sign(d[0])*(L-duplicate['size'][0])/2
                near = local(current.origin, duplicate['T'])[0]
                if 0 < tip*np.sign(near) < 1.7:
                    duplicate['T'][:3,3] += tip*duplicate['T'][:3,0]
                    sel = current.dynamic[::2, ::2] & current.valid_rgb[::2, ::2]
                    pts = local(current.unit[::2, ::2][sel]*current.range[::2, ::2][sel, None]
                                +current.origin, duplicate['T'])
                    l, w, h = duplicate['size']
                    ok = (abs(pts[:,0]) < .5*l+.22) & (abs(pts[:,1]) < .5*w+.08)
                    ok &= (pts[:,2] > .3*h) & (pts[:,2] < .75*h)
                    if ok.sum() > 40:
                        duplicate['color'] = paint_color([current.color[::2, ::2][sel][ok]])
            continue
        segments, patches, track = [], [], []
        for s in scans[::-1]:
            obj = next((a for a in s.actors if a['id'] == actor['id']), None)
            if obj is None:
                continue
            A = obj['transform'].copy()
            if A[:2, 0] @ T[:2, 0] < 0:
                A[:2, :2] *= -1
            sel = s.dynamic[::2, ::2] & s.valid_rgb[::2, ::2]
            pts = local(s.unit[::2, ::2][sel]*s.range[::2, ::2][sel, None]+s.origin, A)
            keep = (abs(pts[:, 0]) < L*.5+.16) & (abs(pts[:, 1]) < W*.5+.14)
            keep &= (pts[:, 2] > .2) & (pts[:, 2] < H+.22)
            if keep.sum() < 8:
                continue
            track.append(s.t)
            segments.append(pts[keep])
            belt = keep & (pts[:, 2] > H*.24) & (pts[:, 2] < .73*H)
            patches.append(s.color[::2, ::2][sel][belt if belt.sum() > 6 else keep][::max(1,int(keep.sum()/400))])
        if not segments:
            continue
        p = np.concatenate(segments)
        bike = actor['kind'] == 3
        tall = H > 2.05
        if not bike:
            # Infer a length only when there is little longitudinal support.
            span = np.ptp(p[:, 0])
            if span < .7*L:
                desired = max(L, min(8.0, W*(2.85 if tall else 1.99)))
                sensor = local(current.origin, T)
                if abs(sensor[0]) > abs(sensor[1]):
                    T[:3, 3] -= np.sign(sensor[0]) * (desired-L)*.5*T[:3, 0]
                    p[:, 0] += np.sign(sensor[0]) * (desired-L)*.5
                L = desired
            elif tall and L < 2.2*W:
                desired = 2.35*W
                sensor = local(current.origin, T)
                T[:3, 3] -= np.sign(sensor[0]) * (desired-L)*.5*T[:3, 0]
                L = desired
            H = max(H, np.percentile(p[:, 2], 99))
        # Fit cabin extent from upper returns, in fractions of overall length.
        top = p[p[:, 2] > .82*H, 0] / L
        left, right = (-.43, .27) if H >= 1.6 else (-.3, .21)
        if len(top) > 12:
            lo, hi = np.percentile(top, [2, 98])
            if hi-lo > .21:
                left, right = np.clip(lo, -.47, -.13), np.clip(hi, .08, .39)
        if tall:
            left, right = -.49, .29
        bodies.append(dict(id=actor['id'], T=T, size=[L, W, H], color=paint_color(patches),
                           cabin=[left, right], scans=track, points=len(p), bike=bike))
    return bodies


def fit_people(scans):
    """Keep a coarse, sensor-coloured human proxy in the dynamic scene.

    People are deliberately separate from the vehicle template.  The proxy is
    only a visible-space carrier for measured RGB/LiDAR returns.  A later body
    prior can replace it without changing detection or tracking.
    """
    current = scans[-1]
    people = []
    for actor in current.actors:
        if actor['kind'] != 4:
            continue
        T = actor['transform'].copy()
        L, W, H = np.asarray(actor['dims'], F).copy()
        samples=[]; tracks=[]
        for s in scans[::-1]:
            obj=next((a for a in s.actors if a['id']==actor['id']),None)
            if obj is None: continue
            A=obj['transform'].copy()
            sel=s.dynamic[::2,::2] & s.valid_rgb[::2,::2]
            p=local(s.unit[::2,::2][sel]*s.range[::2,::2][sel,None]+s.origin,A)
            keep=(abs(p[:,0])<L*.5+.18)&(abs(p[:,1])<W*.5+.18)&(p[:,2]>.1)&(p[:,2]<H+.25)
            if keep.sum():
                samples.append(p[keep]); tracks.append(s.color[::2,::2][sel][keep])
        if samples:
            col=np.median(np.concatenate(tracks).astype(F),axis=0).clip(20,240)
            pts=np.concatenate(samples)
            H=max(H,float(np.percentile(pts[:,2],99)))
        else:
            col=np.array([120,140,150],F)
        people.append(dict(id=actor['id'],T=T,size=[max(L,.42),max(W,.30),max(H,.9)],
                           color=col,cabin=[-.3,.2],glass=np.array([30,38,45]),
                           scans=list(tracks),points=sum(len(x) for x in samples),
                           bike=False,person=True,shape='person'))
    return people


class Body:
    def __init__(self):
        self.triangles, self.colors = [], []

    def face(self, pts, color):
        for i in range(1, len(pts)-1):
            self.triangles.append([pts[0], pts[i], pts[i+1]])
            self.colors.append([color]*3)

    @staticmethod
    def ring(x0, x1, r, z, bevel):
        d = min(bevel, .4*r, (x1-x0)*.2)
        return [(x0+d,-r,z),(x1-d,-r,z),(x1,-r+d,z),(x1,r-d,z),
                (x1-d,r,z),(x0+d,r,z),(x0,r-d,z),(x0,-r+d,z)]

    def shell(self, a, b, paint, top=True):
        for i, shade in enumerate((.86, .98, 1., .93, .76, .72, .79, .87)):
            self.face([a[i-1], a[i], b[i], b[i-1]], paint*shade)
        if top:
            self.face(b, paint*1.13)

    def tire(self, x, y, r, side):
        for k, scale in enumerate((1., .62, .36)):
            radius = r * scale
            color = np.array([[20,23,32],[108,116,132],[51,58,74]][k], F)
            theta = np.arange(12) * np.pi / 6
            xx, zz = x+radius*np.cos(theta), .04+r+radius*np.sin(theta)
            def circle(at):
                return list(zip(xx, np.full_like(xx, at), zz))
            front = circle(y+side*(.035+.006*k))
            if k == 0:
                back = circle(y-side*.18)
                for i in range(12):
                    self.face([front[i-1], front[i], back[i], back[i-1]], color)
            self.face(front, color)

    def build(self, b):
        l, w, h = b['size']
        r = w/2
        paint = np.array(b['color'], F)
        dark = np.array([30, 37, 48], F)
        trim = np.array([69, 76, 91], F)
        glass = np.array([28, 37, 49], F)
        bottom = .19 if h < 2 else .26
        belt = h*(.62 if h < 2 else .47)
        if b['bike']:
            l, r, belt = min(l, 2.4), .21, .68
        base = self.ring(-.49*l,.49*l,r*.96,bottom,.12)
        mid = self.ring(-.50*l,.50*l,r,bottom+.13,.12)
        hood = self.ring(-.48*l,.47*l,r*.97,belt,.115)
        self.face(base, dark)
        self.shell(base, mid, trim, False)
        self.shell(mid, hood, paint)
        start, end = np.array(b['cabin'])*l
        if b['bike']:
            start, end, r = -.28, .13, .2
        tall = h > 2.05
        cab = self.ring(max(-.478*l, start-.06*l), min(.45*l, end+.1*l), r*.94, belt, .065)
        roof = self.ring(start, end, r*(.93 if tall else .82), h-.05, .07)
        self.shell(cab, roof, paint if tall else glass, False)
        self.shell(roof, self.ring(start+.035,end-.035,r*(.90 if tall else .79),h,.08),
                   dark if b['bike'] else paint)
        if not b['bike']:
            for side, i, j in [(-1, 0, 1), (1, 5, 4)]:
                def window(u, v):
                    a, c = np.array(cab[i]), np.array(cab[j])
                    d, e = np.array(roof[i]), np.array(roof[j])
                    return (1-v)*((1-u)*a+u*c) + v*((1-u)*d+u*e) + [0, .006*side, 0]
                spans = [(.74,.98)] if tall else [(.025,.48),(.52,.975)]
                for lo, hi in spans:
                    self.face([window(lo,.07),window(hi,.07),window(hi,.92),window(lo,.92)],
                              glass*.74)
                for u in (.01,.49,.98):
                    if not tall:
                        self.face([window(u,.0),window(u+.018,.0),window(u+.018,1),window(u,1)], trim)
            if tall:
                self.face(np.array([cab[2],cab[3],roof[3],roof[2]])+[.004,0,0], glass)
            for sign in (-1, 1):
                def band(width, low, high, color, offset):
                    self.face([(sign*(.5*l+offset), u*r*width, z*belt)
                               for u,z in ((-1,low),(1,low),(1,high),(-1,high))], color)
                band(.88,.31,.42,dark,.004)
                band(.22,.33,.52,np.array([146,151,166]) if sign < 0 else dark,.008)
                if sign < 0:
                    band(.80,.85,.91,paint*.72,.002)
        for side in (-1, 1):
            for x in (-.32*l,.32*l):
                self.tire(x, side*r*.98, min(.45, max(.24,.17*w)), side)
            for face, light in [(-1, [165,36,31]), (1, [227,204,142])]:
                x = .501*l*face
                self.face([(x,side*r*u, belt*z) for u,z in ((.47,.65),(.83,.65),(.83,.86),(.47,.86))], light)

    def render(self, view, b):
        self.build(b)
        vertices = transform(np.array(self.triangles, F), b['T'])
        view.mesh(vertices, np.clip(np.array(self.colors), 0, 255), 3 if b['bike'] else 2)


def shadows(view, bodies):
    for b in bodies:
        l, w, _ = b['size']
        ground = np.array([[x*l, y*w, .07] for x, y in
                           [(-.54, -.6), (.49, -.6), (.49, .53), (-.54, .53)]], F)
        corners, depth = view.project(transform(ground, b['T']))
        if depth.min() > .3:
            shadow = np.zeros(view.z.shape, np.uint8)
            cv2.fillConvexPoly(shadow, corners.round().astype(np.int32), 255)
            shadow = cv2.GaussianBlur(shadow, (9, 9), 2)
            shade = 1 - .45 * (shadow/255) * (view.owner == 1)
            view.image[:] = (view.image*shade[..., None]).round().astype(np.uint8)


def add_bodies(view, bodies):
    shadows(view,bodies)
    for b in bodies:
        Body().render(view, b)
