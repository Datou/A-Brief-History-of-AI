"""Fit vehicle sections to the current returns and causal track estimates."""
import numpy as np
from geometry640_scene import F, local, transform
from geometry640_vehicles import Body, fit_bodies

DARK = np.array([25, 29, 38], F)
TRIM = np.array([76, 76, 90], F)


def refine(scans):
    now = scans[-1]
    bodies = fit_bodies(scans)
    valid = now.dynamic[::2, ::2] & now.valid_rgb[::2, ::2]
    cloud = now.unit[::2, ::2][valid]*now.range[::2, ::2][valid,None]+now.origin
    colors = now.color[::2, ::2][valid].astype(F)
    for b in bodies:
        T, (l,w,h) = b['T'], b['size']
        p = local(cloud, T)
        gate = (abs(p[:,0]) < l*.5+.26) & (abs(p[:,1]) < w*.5+.12)
        gate &= (p[:,2] > .16) & (p[:,2] < h+.08)
        p, c = p[gate], colors[gate]
        src = local(now.origin, T)
        x,y,z = p.T
        shape = 'saloon'
        paint = b['color'].copy()
        glass = np.array([20,30,39], F)
        # Estimate light glazing separately from body paint using neutral
        # interior samples. Pixels at the very top can include the sky.
        upper = (z > h*.715) & (z < h*.901)
        pale = upper & (c.min(1)>165) & (np.ptp(c, axis=1)<30)
        if pale.sum() > max(7,.14*upper.sum()) and paint.max()-paint.min()>30:
            glass = np.median(c[pale],0)
        if b['bike']:
            shape = 'bike'
        elif h > 2.05:
            # A high, mostly planar end with a broad dark windscreen has
            # very different length support from a recessed loading body.
            top = x[z > .67*h]
            flat = len(top)>24 and np.ptp(np.percentile(top,[5,95])) < .42
            if flat and h > 2.65 and w > 2.1:
                shape = 'bus'
                band = (c[:,2]>80) & (c[:,1]>65) & (c[:,2]>c[:,0]*1.45)
                if band.sum()>12:
                    paint = np.median(c[band],0)
                length = max(l, min(12.,4.94*w))
            else:
                shape = 'truck'
                length = max(l,2.40*w)
            T[:3,3] -= np.sign(src[0])*(length-l)*.5*T[:3,0]
            l = length
        elif len(p)>20:
            # The outermost returns can be mirrors. Use the lower panel to
            # estimate width when both edges are visible.
            lower = y[(z > .25*h)&(z < h*.64)]
            if len(lower)>25:
                lo, hi = np.percentile(lower,[1,99])
                if hi-lo > .74*w:
                    T[:3,3] += np.clip((hi+lo)/2,-.11,.11)*T[:3,1]
                    w = np.clip(hi-lo+.085,.88*w,w)
            high = x[(z > .865*h) & (z < h+.02)]
            if len(high)>16:
                a,d = np.percentile(high,[3,97])/l
                if .18 < d-a < .79:
                    b['cabin'] = [np.clip(a,-.38,-.16), np.clip(d,.09,.34)]
            if h>1.57:
                shape = 'compact' if w<1.86 else 'crossover'
                if src[0]>0 and len(high)>12 and np.ptp(high)<.28*l:
                    b['cabin']=[-.225,np.clip(np.median(high)/l,.095,.23)]
                elif np.mean(glass)>150 and b['cabin'][0]<-.34:
                    b['cabin']=[-.216,.145]
                if src[0] < 0 and len(high)>12 and np.median(high) < -.25*l:
                    shape = 'hatch'
                    b['cabin'] = [-.31,.135]
                # Refine short cars from a broadside observation.
                xlo,xhi=np.percentile(x,[.5,99.5])
                if .77*l < xhi-xlo < .97*l and abs(src[1])>abs(src[0]):
                    T[:3,3] += ((xhi+xlo)*.5)*T[:3,0]
                    l = xhi-xlo+.055
            if l/w>3.15:
                shape='long'
            # A low neutral windscreen can dominate dark body colours.
            chroma = np.ptp(c,axis=1)
            belt = (z>.48*h)&(z<.81*h)&(chroma>46)&(c.max(1)>90)
            if belt.sum()>max(20,len(p)*.06) and paint.max()<100:
                paint = np.median(c[belt],0)
        # Recover paired roof fixtures only from geometrically matched,
        # separate coloured patches above the cabin.
        r,g,blue=c.T
        roof=(z>h*.95)&(abs(x)<l*.24)&(abs(y)<.38*w)
        hot=roof&(r-g>40)&(r-blue>40)
        cold=roof&(blue-r>30)&(g-r>18)
        if min(hot.sum(),cold.sum())>=5:
            a,d=[np.median(p[ok],axis=0) for ok in (hot,cold)]
            if abs(a[0]-d[0])<.21 and abs(a[1]-d[1])>.21:
                b['fixtures']=[(np.median(p[ok],0),np.percentile(c[ok],91,axis=0))
                               for ok in (hot,cold)]
                h-=.14
        if np.mean(glass)>145 and shape=='crossover' and src[0]>0 and b['cabin'][0]<-.32:
            b['cabin']=[-.31,.15]
        b.update(size=[l,w,h], shape=shape, glass=glass, color=paint,
                 observed=len(p), source_direction=src)
    return bodies


class Sections(Body):
    def box(self,x0,x1,y0,y1,z0,z1,color):
        a=[(x0,y0,z0),(x1,y0,z0),(x1,y1,z0),(x0,y1,z0)]
        b=[(x,y,z1) for x,y,_ in a]
        self.face(a,color)
        for i,s in enumerate([.83,1,.92,.86]):
            self.face([a[i-1],a[i],b[i],b[i-1]],color*s)
        self.face(b,color*1.08)

    def cycle(self,b):
        l=b['size'][0]
        for side in (-1,1):
            for x in [-l*.34,l*.34]:
                self.tire(x, side*.053,.285,side)
        self.box(-l*.41,l*.23,-.13,.13,.42,.62,b['color'])
        self.box(-.37,.05,-.13,.13,.61,.71,DARK)
        self.box(.35,.48,-.08,.08,.48,.96,TRIM)
        self.box(-.23,.08,-.16,.16,.7,1.23,DARK)
        self.box(-.13,.09,-.13,.13,1.23,1.46,np.array([153,134,119]))

    def build(self,b):
        if b['bike']:
            return self.cycle(b)
        l,w,h = b['size']
        r=w*.5
        kind=b['shape']
        paint=np.asarray(b['color'],F)
        glass=b['glass']
        truck, bus = kind=='truck', kind=='bus'
        tall=truck or bus
        belt = h*(.55 if tall else (.58 if kind=='compact' else .63))
        bottom = .28 if tall else .19
        top_paint=paint*(1.18 if paint.max()<182 else 1.06)
        if kind=='saloon' and paint.max()<105 and np.ptp(paint)>25:
            top_paint=paint*1.52
        a=self.ring(-l*.484,l*.482,r*.91,bottom,.13)
        mid=self.ring(-l*.50,l*.5,r*.95,bottom+.145,.095)
        sill=self.ring(-l*.485,l*.489,r*.97,belt*.71,.12)
        hood=self.ring(-l*.472,l*.462,r*.925,belt,.13)
        self.face(a,DARK)
        self.shell(a,mid,TRIM if kind not in ('saloon','long','bus') else paint*.81,False)
        self.shell(mid,sill,paint*(.83 if bus else .92),False)
        if not tall and h>1.57:
            self.shell(mid,self.ring(-l*.496,l*.496,r*.982,belt*.56,.095),TRIM*.76,False)
        self.shell(sill,hood,paint)
        self.face(hood,top_paint*1.10)
        if truck:
            start,end=-.24*l,.155*l
            cab=self.ring(-.45*l,.21*l,.948*r,belt,.075)
            roof=self.ring(start,end,.92*r,h-.07,.07)
            self.shell(cab,roof,paint,False)
            self.shell(roof,self.ring(start+.03,end-.025,.91*r,h,.06),paint)
            self.face(np.array([cab[6],cab[7],roof[7],roof[6]])+[-.007,0,0],TRIM*1.65)
            for side in (-1,1):
                strip=np.array([cab[6],cab[7],roof[7],roof[6]])+[-.021,0,0]
                strip[:,1]=side*r*np.array([.94,.791,.791,.94])
                self.face(strip,paint*1.39)
                self.box(-l*.395,l*.154,side*r*.95-.018,side*r*.95+.018,belt-.24,belt-.18,paint*1.29)
            self.box(.21*l,.473*l,-r*.89,r*.89,belt*.58,h*.84,TRIM)
            self.box(.251*l,.478*l,-r*.90,r*.90,h*.6,h*.81,glass)
            self.box(.22*l,.46*l,-r*.9,r*.9,h*.82,h*.86,TRIM*1.35)
            self.box(.475*l,.491*l,-.82*r,.82*r,.23,.43,TRIM)
        else:
            start,end=np.array(b['cabin'])*l
            square = kind in ('long','saloon')
            if bus:
                start,end=-.48*l,.47*l
                cab=self.ring(-.477*l,.468*l,r*.945,belt,.065)
            else:
                slope=.023 if square else .078
                cab=self.ring(max(-.455*l,start-slope*l),min(.418*l,end+slope*l),
                              r*(.84 if square else .85),belt,.052)
            roof=self.ring(start,end,r*(.934 if bus else .73 if square else .67),
                           h-(.097 if square else .064),.046)
            self.shell(cab,roof,paint,False)
            cap=self.ring(start+.032,end-.032,r*(.91 if bus else .70 if square else .64),h,.055)
            self.shell(roof,cap,top_paint*.93)
            if b.get('fixtures'):
                pos=np.mean([v[0][0] for v in b['fixtures']])
                self.box(pos-.136,pos+.136,-.59,.59,h,h+.042,DARK)
                for loc,col in b['fixtures']:
                    self.box(pos-.096,pos+.096,loc[1]-.19,loc[1]+.19,h+.042,h+.146,col)
            for i,j,axis,sign in [(0,1,1,-1),(5,4,1,1),(2,3,0,1),(7,6,0,-1)]:
                def point(u,v):
                    c,d=np.array(cab[i]),np.array(cab[j])
                    e,f=np.array(roof[i]),np.array(roof[j])
                    q=(1-v)*((1-u)*c+u*d)+v*((1-u)*e+u*f)
                    q[axis]+=.015*sign
                    return q
                n=(6 if bus else 3 if kind=='long' else 2 if square else 1) if axis==1 else 1
                lo=.10 if bus else .05
                for k in range(n):
                    u0=(k+.035)/n
                    u1=(k+.965)/n
                    if axis==1 and n==1 and kind in ('compact','crossover'):
                        u0=.42
                    tint=glass
                    if axis==1 and kind=='crossover' and b['source_direction'][0]>0:
                        tint=glass*.62
                    self.face([point(u0,lo),point(u1,lo),point(u1,.928),point(u0,.928)],tint)
            if bus:
                for side in (-1,1):
                    self.box(-.48*l,.48*l,side*r*.971-.012,side*r*.971+.012,
                             h*.35,h*.411,np.array([179,178,162]))
            if kind in ('crossover','compact') and np.mean(glass)>135 and b['source_direction'][0]<-1.2:
                self.box(-.49*l,-.445*l,-.89*r,.89*r,belt+.145,belt+.22,paint)
            if not bus:
                for side in (-1,1):
                    self.box(cab[1][0]-.14,cab[1][0]+.005,side*r*.965-.07,side*r*.965+.07,
                             belt+.05,belt+.15,paint*.85)
        wheel=min(.46,.221*w if h>1.57 else .174*w)
        for side in (-1,1):
            for x in (-.326*l,.318*l):
                self.tire(x,side*.994*r,wheel,side)
                if h>1.57 and not tall:
                    for a in np.linspace(0,np.pi,11)[:-1]:
                        self.face([(x+wheel*k*np.cos(t),side*(r+.014),.04+wheel+wheel*k*np.sin(t))
                                   for t,k in [(a,1),(a,1.16),(a+np.pi/10,1.16),(a+np.pi/10,1)]],TRIM*.86)
            for sign, light in [(-1,[155,39,32]),(1,[197,163,79])]:
                self.face([(.497*l*sign,side*r*u,belt*z) for u,z in
                           ((.51,.64),(.83,.64),(.83,.83),(.51,.83))],light)
        if not bus:
            self.box(-.505*l,-.493*l,-.26,.26,.285,.415,np.array([150,153,169]))

    def insert(self,view,b,tag):
        self.build(b)
        view.mesh(transform(np.asarray(self.triangles,F),b['T']),
                  np.clip(self.colors,0,255),tag)
