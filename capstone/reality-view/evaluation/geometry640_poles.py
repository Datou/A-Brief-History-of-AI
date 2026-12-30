"""Repair thin roadside structures using repeated, measured pole profiles."""
import cv2
import numpy as np
from geometry640_scene import F, transform


def find_poles(scans,poses):
    # Only use the raw beam grid. No interpolated depths as shape evidence.
    samples=[]
    for i,(s,T) in enumerate(zip(scans,poses)):
        mask=s.surface[::2,::2] & (s.measured_range>1)
        q=transform(s.unit[::2,::2][mask]*s.measured_range[mask,None]+s.origin,T)
        samples.append(np.column_stack((q,s.color[::2,::2][mask],np.full(len(q),i))))
    cloud=np.concatenate(samples)
    return fit(cloud)


def fit(cloud):
    x,y,z=cloud[:,:3].T
    sel=(abs(x)<18)&(abs(y)<55)&(z>1.84)&(z<4.65)
    p=cloud[sel]
    if not len(p):
        return []
    grid=np.zeros((920,340),np.uint8)
    u,v=np.rint(p[:,:2]*8+[170,460]).astype(int).T
    grid[v,u]=1
    n,lab,stats,_=cv2.connectedComponentsWithStats(cv2.dilate(grid,np.ones((3,3),np.uint8)))
    labels=lab[v,u]
    poles=[]
    for i in range(1,n):
        if max(stats[i,2:4])>9:
            continue
        a=p[labels==i]
        if len(a)<22 or len(np.unique(a[:,6]))<2 or np.ptp(a[:,2])<1.78:
            continue
        if len(np.unique(np.floor(a[:,2]*3)))<6:
            continue
        lo,hi=np.percentile(a[:,:2],[2,98],axis=0)
        if max(hi-lo)>.45:
            continue
        mid=(lo+hi)*.5
        if abs(mid[0])<2.1:
            continue
        dx=x-mid[0]
        dy=y-mid[1]
        foot=(np.maximum(abs(dx),abs(dy))<.52)&(z<1.17)
        if foot.sum()<8:
            continue
        # Estimate centre from the front of a square shaft and its pedestal.
        half=np.clip(max(hi-lo)*.5,.122,.167)
        if half<.13 and len(a)<160:
            half=.139
        for j in (0,1):
            if hi[j]-lo[j]<half*1.85:
                mid[j]=(hi[j]-half if mid[j]<0 else lo[j]+half)
        dist=np.maximum(abs(x-mid[0]),abs(y-mid[1]))
        vertical=(dist<.24)&(z<6.8)
        shaft=z[vertical]
        if len(shaft)<20 or np.ptp(shaft)<2.35:
            continue
        direction=-np.sign(mid[0])
        sx=(x-mid[0])*direction
        arm=(abs(y-mid[1])<.36)&(sx>.32)&(sx<3.3)&(z>5)&(z<8.8)
        measured=None
        if arm.sum()>9 and np.ptp(sx[arm])>1.:
            end=np.percentile(sx[arm],99)
            tip=arm&(sx>.57*end)
            level=np.median(z[tip])
            if np.std(z[tip])<.38 and abs(level-shaft.max())<1.:
                measured=[level,end]
        color=np.median(a[:,3:6],0)
        poles.append(dict(center=mid,radius=half,source=measured,points=len(a),
                          top=float(shaft.max()),color=color))
    # Without a matching complete arm elsewhere, leave the observed geometry.
    donors=[p for p in poles if p['source'] is not None]
    out=[]
    for p in poles:
        matches=[d for d in donors if abs(d['radius']-p['radius'])<.05]
        if not matches or p['top']<3.3:
            continue
        # Distant objects provide the profile. Preserve their measured
        # silhouettes instead of overwriting them with the fitted shape.
        if p['points']<80 or np.linalg.norm(p['center'])>20:
            continue
        if p['source'] is None and p['top']<5.2 and p['top']+.35<1.52+.40*np.linalg.norm(p['center']):
            continue
        p['profile']=p['source'] or np.median([q['source'] for q in matches],0)
        p['supporting_lights']=[dict(center=q['center'],measurement=q['source'])
                                for q in ([p] if p['source'] else matches)]
        p['color']=np.clip(p['color'],[45,55,75],[97,107,142])
        out.append(p)
    return out


def visible_poles(view,poles):
    out=[]
    for p in poles:
        x,y=p['center']
        h,length=p['profile']
        corners=np.array([[x-np.sign(x)*d,y+dy,z] for d in (-.6,length+.6)
                          for dy in (-.6,.6) for z in (0,h+.6)],F)
        uv,z=view.project(corners)
        if max(z)>.25 and np.all(uv.max(0)>=0) and np.all(uv.min(0)<[640,360]):
            out.append(p)
    return out


def remove_fragments(scans,poses,poles):
    if not poles:
        return
    for s,T in zip(scans,poses):
        q=transform(s.unit*s.range[...,None]+s.origin,T)
        x,y,z=np.moveaxis(q,-1,0)
        remove=np.zeros_like(s.surface)
        for p in poles:
            cx,cy=p['center']
            height,reach=p['profile']
            sx=(x-cx)*-np.sign(cx)
            inside=(abs(sx)<.44)&(abs(y-cy)<.45)
            inside|=(sx>-.36)&(sx<reach+.42)&(abs(y-cy)<.39)&(z>height-1.5)
            remove|=inside&(z<height+.5)
        # Mixing a distant wall with a much nearer beam generates thin,
        # floating triangles. Require neighbouring ranges to support a far
        # sample along rays crossing a large depth jump.
        r=s.range
        nearest=cv2.erode(np.where(r>1,r,1e3),np.ones((5,5),np.uint8))
        s.surface &= ~((r>48)&(nearest<.55*r))
        # Exclude mixed near and far samples adjacent to the replaced mesh.
        grow=cv2.dilate(remove.astype(np.uint8),np.ones((5,5),np.uint8))
        s.surface &= ~grow.astype(bool)


def draw_poles(view,poles):
    tri,colors=[],[]
    def quad(a,b,c,d,rgb):
        tri.extend([[a,b,c],[a,c,d]])
        colors.extend([[rgb]*3,[rgb]*3])
    for pole in poles:
        x,y=pole['center']
        level,reach=pole['profile']
        radius=pole['radius']
        color=np.asarray(pole['color'])
        sign=-np.sign(x)
        bend=min(.99,reach*.48)
        path=[(0,.04,0,radius*2),(0,1.12,0,radius*2),(0,1.55,0,radius),
              (0,level-bend,0,radius)]
        for angle in np.linspace(0,np.pi/2,11)[1:]:
            path.append((bend*(1-np.cos(angle)),level-bend+bend*np.sin(angle),angle,radius))
        path.extend([(max(bend+.01,reach-.7),level,np.pi/2,radius),
                     (reach,level,np.pi/2,.75*radius)])
        prev=None
        for d,z,angle,r in path:
            center=np.array([x+sign*d,y,z])
            a=np.array([sign*np.cos(angle),0,-np.sin(angle)])*r
            b=np.array([0,r,0])
            ring=[center-a-b,center+a-b,center+a+b,center-a+b]
            if prev is not None:
                for j,shade in enumerate([.76,1.08,.94,.90]):
                    tone=color*shade*(.89+.07*z)
                    if z>4:
                        tone+=np.clip((z-4)/2,0,1)*np.array([36,33,19])
                    quad(prev[j-1],prev[j],ring[j],ring[j-1],tone)
            prev=ring
        quad(*prev,color)
        tip=x+sign*reach
        bulb=[[tip-sign*t,y+s*.175,level-radius] for s,t in [(-1,0),(-1,.66),(1,.66),(1,0)]]
        quad(*bulb,color*.45)
    if tri:
        view.mesh(np.array(tri,F),np.clip(colors,0,255),9)
