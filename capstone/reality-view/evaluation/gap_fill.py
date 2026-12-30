"""Surface completion by conditional retrieval. Does not read target views."""
import argparse
import json
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from geometry640_scene import View,F
from geometry640_vehicles import Body
from geometry640_render import save,serialize
from geometry640_sensors import WORK
from prior_split import TEST,FRAMES,YAWS
from gap_audit import ROOT,DEV,NAMES,read
from gap_planes import feature,N


def estimate(p,bank):
    v=feature(p)
    scale=[1.15,1.05,1.05,44,44,44,56,56,56]
    dist=np.linalg.norm((bank[:,:9]-v)/scale,axis=1)
    near=np.argsort(dist)[:7]
    # Reject poor matches. The highest observed point is a lower bound on
    # the maximum roof elevation, even for a wall cut by the sensor FoV.
    score=dist[near[0]]
    if score>1.55:
        return
    weights=1/(.10+dist[near]**2)
    value=np.average(bank[near,9:],axis=0,weights=weights)
    depth=value[0]
    line=gaussian_filter1d(value[1:N+1],1.05)
    if line.max()<p['top']-.3 or line.max()>p['peak']*2.18:
        return
    if p['side']>3:
        depth=p['side']
    # When the sensor sees well above the eave, only extend a recorded edge.
    angle=np.arctan2(p['top']-1.55,np.hypot(p['x'],max(abs(p['hi']),abs(p['lo']))))
    if angle<.295 and line.max()>p['peak']+1.3:
        return
    return dict(height=line,depth=float(depth),rgb=value[-3:],distance=score)


def extend(view,p,est):
    sign=np.sign(p['x'])
    x=p['x']+sign*.05
    far=x+est['depth']*sign
    lo,hi=p['lo'],p['hi']
    if min(x,far)<view.origin[0]<max(x,far) and lo<view.origin[1]<hi:
        return
    mesh=Body()
    line=est['height']
    paint=est['rgb']
    wall=np.array(p['wall'],F)
    upper=np.array(p['upper'],F)
    bright=np.clip(upper-wall,-18,18)
    shade=np.clip(wall+bright,15,220)
    side=np.clip(wall*.45+100,50,190)
    # Under the cap, keep the upper wall darker where the eave casts shade.
    base=max(.5,min(line)-1.)
    for j in range(N-1):
        a,b=np.array([j,j+1])/(N-1)
        u,v=lo+a*(hi-lo),lo+b*(hi-lo)
        h,k=line[j],line[j+1]
        mesh.face([(x,u,.05),(x,v,.05),(x,v,base),(x,u,base)],shade)
        mesh.face([(x,u,base),(x,v,base),(x,v,k-.16),(x,u,h-.16)],wall*.92)
        mesh.face([(far,u,.05),(far,v,.05),(far,v,k),(far,u,h)],side*.77)
        lip=x-sign*.39
        mesh.face([(lip,u,h),(lip,v,k),(far,v,k),(far,u,h)],paint)
        mesh.face([(lip,u,h),(lip,v,k),(lip,v,k-.33),(lip,u,h-.33)],paint*.14)
        mesh.face([(lip,u,h-.33),(lip,v,k-.33),(x,v,k-.16),(x,u,h-.16)],paint*.12)
    for y,h in [(lo,line[0]),(hi,line[-1])]:
        mesh.face([(x,y,.05),(far,y,.05),(far,y,h-.18),(x,y,h-.18)],side)
        mesh.face([(x-sign*.39,y,h),(far,y,h),(far,y,h-.24),(x-sign*.39,y,h-.24)],paint*.36)
    view.mesh(np.asarray(mesh.triangles,F),np.clip(mesh.colors,0,255),8)


def combine(view,z,owner,image):
    # Never displace a vehicle, pole or near measurement with inferred geometry.
    proposal=view.owner==8
    use=proposal&(view.z<z-.09)&np.isin(owner,[0,1,7,8])
    use&=(owner!=7)|(view.z<z-1.5)
    for layer,src in zip((view.z,view.owner,view.image),(z,owner,image)):
        layer[~use]=src[~use]
    return use


def fill(name,t,bank):
    ps=json.loads((ROOT/'planes'/f'{name}-{t}.json').read_text())
    matched=[(p,estimate(p,bank)) for p in ps]
    total=[]
    for yaw in YAWS:
        key=f'{name}-f{t}-yaw{yaw}'
        src=(DEV if name in TEST else ROOT)/'results'/key
        folder=ROOT/'results'/key
        folder.mkdir(parents=True,exist_ok=True)
        view=View(WORK,yaw)
        for p,est in matched:
            if est:
                extend(view,p,est)
        with np.load(src/'vehicle.npz') as raw:
            changed=combine(view,raw['depth'],raw['owner'],read(src/'vehicle.png'))
        save(view,folder,'filled')
        cv2.imwrite(str(folder/'mask.png'),changed.astype(np.uint8)*255)
        total.append(int(changed.sum()))
    (ROOT/'planes'/f'{name}-{t}-fits.json').write_text(json.dumps(matched,default=serialize))
    print(name,t,total,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--dev',action='store_true')
    args=ap.parse_args()
    cv2.setNumThreads(1)
    bank=np.load(ROOT/'bank.npy')
    for name in TEST if args.dev else NAMES:
        for t in FRAMES:
            fill(name,t,bank)
