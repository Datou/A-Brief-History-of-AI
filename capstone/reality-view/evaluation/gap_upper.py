"""Post-audit trial. Continue only observed vertical strips cut by the LiDAR field of view."""
import json
import numpy as np
import cv2
from gap_audit import NAMES,ROOT,read
from geometry640_sensors import WORK,Clip
from geometry640_scene import View,ring_maps,F
from geometry640_render import save
from prior_split import FRAMES,YAWS


def sample(clip,t):
    focal=144/np.tan(np.deg2rad(clip.calib[0]['fovY']/2))
    unit,cam,u,v=ring_maps(clip.az,clip.nch,float(focal))
    images=np.hstack([cv2.imread(str(clip.image_path(t,j))) for j in range(6)])
    coords=(u+cam*480).astype(F)
    color=cv2.remap(images,coords,v,cv2.INTER_LINEAR)[:,:,::-1]
    r=clip.range_image(t).astype(F)*(clip.lidar['range']/65535)
    xyz=r[...,None]*unit[::2,::2]+[0,clip.lidar['mountAhead'],clip.lidar['mountHeight']]
    return xyz,color[::2,::2]


def bands(xyz,rgb,bank):
    # Find runs of uppermost rays that end on the same wall. Roof corners,
    # open sky and low terraces with free space above interrupt the run.
    hit=xyz[-1]
    gain=bank[:,10:-3].max(1)-bank[:,1]
    rise=np.clip(np.median(gain[gain>0]),1.,3.)
    for axis in (0,1):
        along=1-axis
        col=hit[:,axis]
        valid=(abs(hit[:,0])>5)&(abs(col)>4)&(hit[:,2]>4)&(hit[:,2]<19)
        ids=np.where(valid)[0]
        if len(ids)<5:
            continue
        cuts=(np.diff(ids)>1)|(abs(np.diff(col[ids]))>.34)
        for run in np.split(ids,np.flatnonzero(cuts)+1):
            if len(run)<6:
                continue
            front=np.median(col[run])
            run=run[abs(col[run]-front)<.295]
            if len(run)<6 or np.ptp(hit[run,along])<1.45:
                continue
            # Require vertical support underneath the clipped profile.
            mask=abs(xyz[-35:,:,axis][:,run]-front)<.34
            if mask.mean()<.65:
                continue
            current=hit[run]
            lo,hi=np.percentile(current[:,along],[.2,99.8])
            if hi-lo>30:
                continue
            color=rgb[-14:-2,run].reshape(-1,3)
            paint=np.median(color,0).astype(F)
            if paint[1]-paint[0]>24:
                continue
            # A lower wall can have an opening or a step immediately next to
            # the clipped section. Limit extrapolation to supported columns.
            floor=max(2.,current[:,2].min()-.42)
            h=np.percentile(current[:,2],98)+rise
            def point(s,z):
                return [front,s,z] if axis==0 else [s,front,z]
            a,b,c,d=point(lo,floor),point(hi,floor),point(hi,h),point(lo,h)
            yield [[a,b,c],[a,c,d]],paint


def apply(view,facets,folder):
    with np.load(folder/'filled.npz') as data:
        z,owner=data['depth'],data['owner']
    img=read(folder/'repair.png')
    if facets:
        pts=np.asarray([p for p,c in facets],F).reshape(-1,3,3)
        rgb=np.repeat([c for p,c in facets],6,axis=0).reshape(-1,3,3)
        view.mesh(pts,rgb,8)
    eligible=(view.owner==8)&(view.z<z)&(owner==0)
    for dst,src in zip((view.image,view.z,view.owner),(img,z,owner)):
        dst[~eligible]=src[~eligible]
    save(view,folder,'upper')
    return int(eligible.sum())


if __name__=='__main__':
    cv2.setNumThreads(1)
    bank=np.load(ROOT/'bank.npy')
    for name in NAMES:
        clip=Clip(ROOT/'logs'/name)
        for t in FRAMES:
            facets=list(bands(*sample(clip,t),bank))
            counts=[apply(View(WORK,yaw),facets,ROOT/'results'/f'{name}-f{t}-yaw{yaw}') for yaw in YAWS]
            print(name,t,len(facets),counts,flush=True)
