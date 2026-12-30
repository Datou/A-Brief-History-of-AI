"""Display-only goal preview. Inputs are the selected perception result and CAN odometry."""
import math
import cv2
import numpy as np
from geometry640_scene import View
from drive_surface import ROOT,mesh

def target_pose(bay,x,y,theta):
    goal=np.array([bay['x'],bay['side']*(bay['entry']+bay['end'])/2])
    c,s=math.cos(theta),math.sin(theta)
    rot=np.array([[c,s],[-s,c]])
    return (goal-[x,y])@rot,-bay['side']*rot

def preview(rgb,camera,bay,x,y,theta,phase,depth=None):
    if not bay or phase in ('obstacle','parked','no_clear_bay','braking'):return rgb
    center,rotation=target_pose(bay,x,y,theta)
    u=np.clip((np.linalg.norm(center)-.65)/3.6,0,1)
    opacity=u*u*(3-2*u)
    if opacity<=0:return rgb
    view=View(ROOT,0,camera=camera)
    v=mesh()
    xyz=v[:,:,:3].copy()
    xyz[:,:,:2]=xyz[:,:,:2]@rotation+center
    tone=v[:,:,3:].mean(2,keepdims=True)/255
    colors=np.clip(np.array([38,100,172])+tone*[208,182,110],0,255)
    view.mesh(xyz,colors,1)
    mask=view.owner==1
    if depth is not None:mask&=view.z<depth+.02
    # Preserve the ego vehicle and intent ribbon during overlap.
    ego=View(ROOT,0,camera=camera)
    ego.mesh(v[:,:,:3],v[:,:,3:],1)
    blue=(rgb[:,:,2]>200)&(rgb[:,:,0]<70)&(rgb[:,:,1]>90)
    edge=mask&~cv2.erode(mask.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
    shade=view.image.copy()
    shade[edge]=[172,234,255]
    weight=opacity*np.where(edge,.88,.54)*mask*(ego.owner==0)*~blue
    out=rgb.copy()
    out[mask]=np.rint(rgb[mask]+(shade[mask].astype(float)-rgb[mask])*weight[mask,None]).astype(np.uint8)
    return out

if __name__=='__main__':
    from entry_movie import BASE,camera,encode,dump
    import json,sys
    d=BASE/sys.argv[1]
    rows=json.loads((d/'path.json').read_text())
    dest=d/'target'
    dest.mkdir(exist_ok=True)
    changed=[]
    for r in rows:
        stem=f"{r['t']:03d}.png"
        src=cv2.imread(str(d/'switch'/stem))[:,:,::-1]
        output=preview(src,camera(r['elapsed']),r['bay'],r['x'],r['y'],r['theta'],r['phase'])
        if np.any(src!=output):changed.append(r['t'])
        assert cv2.imwrite(str(dest/stem),output[:,:,::-1])
    hz=json.loads((d/'index.json').read_text())['hz']
    assert changed[0]==next(r['t'] for r in rows if r['bay']) and changed[-1]<rows[-1]['t']
    print(changed[0],changed[-1])
    for rate in (1,3):encode(dest,rows,hz,rate)
    dump(dest/'preview.json',dict(frames=changed,hz=hz))

