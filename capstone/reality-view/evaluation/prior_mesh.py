"""Generic loft and height-field decoders. No vehicle or roof subtype selection."""
import numpy as np
from geometry640_scene import F, transform
from geometry640_vehicles import Body
from geometry640_roofs import complete
from prior_features import CAR_N,ROOF_N


def decode_car(b,y):
    d=np.asarray(b['size'],F)
    T=b['T'].copy()
    T[:3,3]+=T[:3,:2]@(y[3:5].clip(-.13,.13)*d[:2])
    size=d*y[:3].clip(.8,1.24)
    s=y[5:].reshape(CAR_N,6).copy()
    s[:,0]=(s[:,0]*d[2]).clip(.38*size[2],1.04*size[2])
    # Cross-section labels use the 3rd to 97th percentile width.
    s[:,1]=(s[:,1]/.94).clip(.66,1.02)*size[1]/2
    s[:,2]=(s[:,2]*size[1]/2).clip(.44*s[:,1],s[:,1])
    s[:,3:]=s[:,3:].clip(0,1)*255
    return dict(b,T=T,size=size,shape='learned',sections=s)


def loft(view,b,tag):
    mesh=Body()
    l,w,h=b['size']
    paint=np.array(b['color'],F)
    rings=[]
    for x,(z,r,u,*rgb) in zip(np.linspace(-l/2,l/2,CAR_N),b['sections']):
        belt=min(.6*h,z-.075)
        half=[(x,r*.95,.17),(x,r,.29),(x,r,belt),(x,u,z-.05),(x,u*.96,z)]
        ring=[(x,-y,a) for x,y,a in half]+half[::-1]
        rings.append((ring,np.array(rgb)))
    glass=np.array([28,37,48])
    for j,((a,p),(c,q)) in enumerate(zip(rings,rings[1:])):
        top=(p+q)/2
        upper=glass if min(a[3][2],c[3][2])>.65*h and j%5 else paint*.85
        shades=[paint*.52,paint*.86,upper,paint,top,paint,upper,paint,paint*.52,paint*.35]
        for i,color in enumerate(shades):
            k=(i+1)%10
            mesh.face([a[i],a[k],c[k],c[i]],color)
    for side,(ring,_) in zip((-1,1),(rings[0],rings[-1])):
        for i in range(4):
            color=glass if i==2 and ring[3][2]>.7*h else paint*.83
            mesh.face([ring[i],ring[i+1],ring[8-i],ring[9-i]],color)
        for sign in (-1,1):
            mesh.tire(.32*side*l,.47*sign*w,min(.45,.17*w),sign)
            mesh.face([(side*(l/2+.006),sign*ring[1][1]*u,ring[2][2]*v)
                       for u,v in ((.5,.65),(.84,.65),(.84,.86),(.5,.86))],
                      [169,35,30] if side<0 else [224,205,143])
    view.mesh(transform(np.array(mesh.triangles,F),b['T']),np.clip(mesh.colors,0,255),tag)


def roof_grid(block,y):
    lo,hi,h,wall,top=block
    heights=y[:-3].reshape(ROOF_N,ROOF_N).clip(.5,1.6)*h
    if lo[0]+hi[0]<0:
        heights=heights[::-1]
    xy=np.linspace(lo,hi,ROOF_N)
    x,yy=np.meshgrid(*xy.T,indexing='ij')
    return np.stack([x,yy,heights],2),y[-3:].clip(.05,.98)*255


def buildings(view,blocks,outputs,roofs):
    fallback=[r for r in roofs if not any(
        blocks[i][0][0]-.75<r['x']<blocks[i][1][0]+.75 and
        blocks[i][0][1]<.5*(r['lo']+r['hi'])<blocks[i][1][1] for i in outputs)]
    complete(view,[b for i,b in enumerate(blocks) if i not in outputs],fallback)
    old=view.image.copy(),view.z.copy(),view.owner.copy()
    mesh=Body()
    for i,y in outputs.items():
        lo,hi,h,wall,top=blocks[i]
        if np.all(view.origin[:2]>lo) and np.all(view.origin[:2]<hi):
            continue
        grid,paint=roof_grid(blocks[i],y)
        a,b,c,d=grid[:-1,:-1],grid[1:,:-1],grid[1:,1:],grid[:-1,1:]
        normal=np.cross(b-a,d-a)
        normal/=np.linalg.norm(normal,axis=2,keepdims=True)
        colors=paint*(.78+.3*(normal@np.array([-.4,-.45,.8]))[...,None])
        faces=np.stack([a,b,c,a,c,d],axis=2).reshape(-1,3,3)
        view.mesh(faces,np.repeat(colors.reshape(-1,1,3),6,axis=1).reshape(-1,3,3).clip(0,255),10)
        for k,edge in enumerate((grid[0],grid[-1],grid[:,0],grid[:,-1])):
            for p,q in zip(edge,edge[1:]):
                mesh.face([p,q,[*q[:2],.04],[*p[:2],.04]],wall*(.91 if k<2 else 1.))
    if mesh.triangles:
        view.mesh(np.asarray(mesh.triangles,F),np.clip(mesh.colors,0,255),11)
    keep=np.isin(view.owner,[8,10,11])&(old[2]==7)&(old[1]<view.z+8)
    for layer,src in zip((view.image,view.z,view.owner),old):
        layer[keep]=src[keep]
