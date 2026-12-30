"""Roof completion from repeated street-facing LiDAR walls and observed eaves."""
import numpy as np
from geometry640_scene import F, transform
from geometry640_facades import draw_envelopes


def fit_roofs(scans,poses,blocks):
    points=[]
    for s,T in zip(scans,poses):
        sel=s.surface[::2,::2] & (s.height[::2,::2]>1.8)
        points.append(transform(s.unit[::2,::2][sel]*s.range[::2,::2][sel,None]+s.origin,T))
    p=np.concatenate(points)
    roofs=[]
    for lo,hi,h,wall,top in blocks:
        length,width=hi-lo
        if not (5.4<width<14 and length>5 and 4.5<h<10):
            continue
        side=0 if lo[0]>0 else 1
        x=[lo[0],hi[0]][side]
        near=p[(abs(p[:,0]-x)<.76)&(p[:,1]>lo[1]-.55)&(p[:,1]<hi[1]+.55)]
        if len(near)<300:
            continue
        strip=near[near[:,2]<3.9]
        if len(strip)<100:
            continue
        front=np.median(strip[:,0])
        strip=strip[abs(strip[:,0]-front)<.12]
        if len(strip)<100:
            continue
        y0,y1=np.percentile(strip[:,1],[.5,99.5])
        span=y1-y0
        if span<.82*width or span<5.2:
            continue
        cross=p[(abs(p[:,0]-front)<.53)&(p[:,1]>=y0-.55)&(p[:,1]<=y1+.55)]
        # A roof lip protrudes toward the street relative to the vertical wall.
        lip=cross[((front-cross[:,0])*(1-2*side)>.18)&(cross[:,2]>3.65)]
        if len(lip)<18:
            continue
        sidewall=p[(np.minimum(abs(p[:,1]-y0),abs(p[:,1]-y1))<.18)&
                   (p[:,0]>lo[0]+.5)&(p[:,0]<hi[0]+1.4)&(p[:,2]<10.)]
        if len(sidewall)<60:
            continue
        # Near the car, vertical field of view truncates the wall. Use the
        # upper envelope along the far part of the side for the actual eave.
        farwall=sidewall[abs(sidewall[:,0]-front)>.53*length]
        if len(farwall)<30:
            farwall=sidewall
        edge=np.percentile(farwall[:,2],98)
        # Exclude parapets when the beam hits the continuous side panel.
        if edge<5.:
            edge=np.percentile(farwall[:,2],96)
        shed=bool(np.mean(top)<60 and edge>7 and np.ptp(farwall[:,2])>2.)
        eave=np.clip(edge-.14,3.9,6.7)
        if shed:
            eave=np.clip(np.percentile(lip[:,2],75),5.6,6.35)
        upper=np.percentile(lip[:,2],96)
        if not shed and upper-eave<.68 and h-eave<1.35:
            continue
        # Arc or sloped cap. Estimate the rise from visible gable and span
        # when the top lies above the vertical LiDAR field of view.
        rise=np.clip(max(upper-eave,.259*span),.16*span,.297*span)
        if shed:
            rise=np.clip(edge-eave,1.55,3.6)
        far=np.percentile(sidewall[:,0],99 if side==0 else 1)
        if abs(far-front)<.71*length:
            far=[hi[0],lo[0]][side]
        roofs.append(dict(x=front,far=far,lo=y0,hi=y1,eave=eave,rise=rise,shed=shed,
                          wall=wall,top=top,sign=1-2*side,support=len(lip)))
    return roofs


def roof_mesh(view,roofs):
    triangles,colors=[],[]
    def quad(a,b,c,d,color):
        triangles.extend([[a,b,c],[a,c,d]])
        colors.extend([[color]*3,[color]*3])
    for roof in roofs:
        x,far,lo,hi,eave,rise,wall,top,sign=[roof[k] for k in
            ('x','far','lo','hi','eave','rise','wall','top','sign')]
        if min(x,far)<view.origin[0]<max(x,far) and lo<view.origin[1]<hi:
            continue
        span=hi-lo
        color=np.clip(top*.22+wall*.78,50,165)
        color=(color*.45+np.array([78,69,79]))*.84
        if roof['shed']:
            widths=[0,.59,.81,1.]
            for j in range(3):
                x1=x-.21*sign+(far-x)*widths[j]
                x2=x-.21*sign+(far-x)*widths[j+1]
                z0=eave+.055
                z1=z0+min(3.,rise*1.43)*(.81 if j else 1)
                quad([x1,lo-.32,z0],[x2,lo-.32,z1],[x2,hi+.22,z1],[x1,hi+.22,z0],color*(1.45-.1*j))
                quad([x1,lo-.32,z0],[x2,lo-.32,z1],[x2,lo-.32,z0-.35],[x1,lo-.32,z0-.35],color*.17)
                quad([x1,lo-.32,z0],[x1,hi+.22,z0],[x1,hi+.22,z0-.26],[x1,lo-.32,z0-.26],color*.24)
            continue
        def at(t,s,z=0):
            return [s,lo-.38+t*(span+.76),eave+.11+rise*np.sin(t*np.pi)**1.32+z]
        for j in range(28):
            a,b=j/28,(j+1)/28
            left,right=x-.51*sign,far+.08*sign
            quad(at(a,left),at(a,right),at(b,right),at(b,left),color*(.94+.26*np.sin(np.pi*a)))
            quad(at(a,left,-.32),at(a,left),at(b,left),at(b,left,-.32),color*.12)
            u=x+.015*sign
            p,q=at(a,u,-.15),at(b,u,-.15)
            p[1]=np.clip(p[1],lo,hi)
            q[1]=np.clip(q[1],lo,hi)
            quad(p,q,[*q[:2],eave-1.62],[*p[:2],eave-1.62],wall*(.91+.07*np.sin(a*np.pi)))
        for t in (0,1):
            p,q=at(t,left),at(t,right)
            quad(p,q,[*q[:2],eave-.17],[*p[:2],eave-.17],color*.15)
            u=lo+.015 if t==0 else hi-.015
            shade=np.clip(wall*.32+np.array([150,137,133]),75,193)
            quad([x,u,eave],[far,u,eave],[far,u,eave-1.75],[x,u,eave-1.75],shade)
    if triangles:
        view.mesh(np.array(triangles,F),np.clip(colors,0,255),8)


def complete(view,blocks,roofs):
    # Preserve source measurements in recesses. Fit the old planar proxy only
    # in gaps farther than the observed surface and never over a near wall.
    old=(view.image.copy(),view.z.copy(),view.owner.copy())
    fitted=[]
    for lo,hi,h,wall,top in blocks:
        roof=next((r for r in roofs if lo[0]-.75<r['x']<hi[0]+.75
                   and lo[1]<.5*(r['lo']+r['hi'])<hi[1]),None)
        if roof and roof['support']<1000:
            h=min(h,roof['eave']-.08)
        fitted.append((lo,hi,h,wall,top))
    draw_envelopes(view,fitted)
    keep=(view.owner==8)&(old[2]==7)&(old[1]<view.z+8)
    for layer,src in zip((view.image,view.z,view.owner),old):
        layer[keep]=src[keep]
    # Deduplicate coincident fragments along the measured lip by selecting
    # the continuous fitted roof if the two elevations agree closely.
    before=view.image.copy(),view.z.copy(),view.owner.copy()
    view.z[:]=1e4
    roof_mesh(view,roofs)
    near=(view.z<1e3)&(before[2]==7)&(abs(view.z-before[1])<.19)
    near &= (view.origin[2]+view.rays[...,2]*view.z>5.8)
    use=(view.z<before[1])|near
    # Dense measured lips supply better depth than the analytic cap.
    # Preserve them in front of the fitted roof.
    points=view.origin+view.rays*before[1][...,None]
    for r in roofs:
        if r['support']<1000:
            continue
        lip=(before[2]==7)&(points[...,2]>r['eave']-.2)
        lip&=(abs(points[...,0]-r['x'])<.85)&(points[...,1]>r['lo']-.7)&(points[...,1]<r['hi']+.7)
        use[lip]=False
    for layer,src in zip((view.image,view.z,view.owner),before):
        layer[~use]=src[~use]
