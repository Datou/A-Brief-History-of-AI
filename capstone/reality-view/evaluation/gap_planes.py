"""Measure a street-facing plane even when no perpendicular wall is visible."""
import cv2
import numpy as np

N=24


def planes(xyz,rgb,valid):
    x,y,z=xyz[valid].T
    c=rgb[valid]
    inside=(abs(x)>4.6)&(abs(x)<23)&(abs(y)<32)&(z>1.05)&(z<12)
    x,y,z,c=x[inside],y[inside],z[inside],c[inside]
    keys=np.round(10*x).astype(int)+240
    hist=np.bincount(keys,minlength=481)
    used=[]
    for k in np.argsort(-hist):
        if hist[k]<145:
            break
        if any(abs(k-r)<3 for r in used):
            continue
        used.append(k)
        seed=(k-240)/10
        idx=np.where(abs(x-seed)<.145)[0]
        idx=idx[np.argsort(y[idx])]
        for group in np.split(idx,np.where(np.diff(y[idx])>.65)[0]+1):
            if len(group)<175:
                continue
            front=np.median(x[group])
            subset=group[abs(x[group]-front)<.092]
            if len(subset)<155:
                continue
            lo,hi=np.percentile(y[subset],[.3,99.7])
            span=hi-lo
            if not 3.7<span<23 or lo>17 or hi< -24:
                continue
            top=np.percentile(z[subset],99.6)
            med=np.median(c[subset],0)
            if top<3.15 or np.percentile(z[subset],8)>2.45 or med[1]-med[0]>30:
                continue
            # Wide flat sections must have returns at both low and high elevations.
            u=np.clip(((y[subset]-lo)*10/span).astype(int),0,9)
            bottom=np.bincount(u[z[subset]<2.35],minlength=10)
            upper=np.bincount(u[z[subset]>2.55],minlength=10)
            if ((bottom>1)&(upper>1)).sum()<6:
                continue
            front=float(front)
            sign=np.sign(front)
            beyond=(x-front)*sign
            near=(y>lo-.4)&(y<hi+.4)&(beyond>-.75)&(beyond<.65)
            peak=np.percentile(z[near],99.7)
            topcolor=np.median(c[near&(z>top-.45)],0)
            side=(np.minimum(abs(y-lo),abs(y-hi))<.32)&(beyond>.4)&(beyond<18)
            side_depth=np.percentile(beyond[side],99) if side.sum()>50 else 0
            yield dict(x=front,lo=lo,hi=hi,wall=med,top=top,peak=peak,upper=topcolor,
                       side=side_depth,n=len(subset))


def from_scan(scan):
    xyz=scan.unit[::2,::2]*scan.measured_range[...,None]+scan.origin
    return list(planes(xyz,scan.color[::2,::2],scan.valid_rgb[::2,::2] & ~scan.dynamic[::2,::2]))


def training_target(p,q,rgb):
    depth=(q[:,0]-p['x'])*np.sign(p['x'])
    u=(q[:,1]-p['lo'])/(p['hi']-p['lo'])
    ok=(u>0)&(u<1)&(depth>-.9)&(depth<18)&(q[:,2]>2.6)
    strip=ok&(depth<4.5)
    if strip.sum()<110:
        return
    b=(u[strip]*N).astype(int)
    z=q[strip,2]
    line=np.array([np.median(z[b==j]) if (b==j).sum()>3 else 0 for j in range(N)])
    valid=np.where(line>0)[0]
    if len(valid)<.72*N:
        return
    line=np.interp(np.arange(N),valid,line[valid])
    if np.percentile(line,85)<p['top']-.7:
        return
    distance=np.percentile(depth[ok],97.5)
    if distance<3:
        return
    return np.r_[distance,line,np.median(rgb[strip],0)*255]


def feature(p):
    return np.r_[p['hi']-p['lo'],p['top'],p['peak'],p['wall'],p['upper']]


def learn():
    from prior_train import label_cloud
    from prior_split import BASE,TRAIN,anchors
    from geometry640_sensors import LOGS,Clip
    from geometry640_scene import ring_maps
    from gap_audit import ROOT
    data=[]
    cv2.setNumThreads(1)
    for name in TRAIN:
        clip=Clip(LOGS/name)
        unit,cam,x,y=ring_maps(clip.az,clip.nch,float(144/np.tan(np.deg2rad(clip.calib[0]['fovY']/2))))
        origin=np.array([0,clip.lidar['mountAhead'],clip.lidar['mountHeight']])
        rows=0
        for t in anchors(clip.n):
            d=clip.range_image(t)*(clip.lidar['range']/65535)
            xyz=unit[::2,::2]*d[...,None]+origin
            images=np.hstack([cv2.imread(str(clip.image_path(t,j))) for j in range(6)])
            colors=cv2.remap(images,(x+480.*cam)[::2,::2].astype('f'),y[::2,::2],cv2.INTER_LINEAR)[:,:,::-1]
            ps=list(planes(xyz,colors,(d>1)&(y[::2,::2]>=0)&(y[::2,::2]<288)))
            if not ps:
                continue
            _,cloud=label_cloud(BASE/'supervision'/name,t)
            for p in ps:
                target=training_target(p,*cloud)
                if target is not None:
                    data.append(np.r_[feature(p),target])
                    rows+=1
        print(name,rows,flush=True)
    np.save(ROOT/'bank.npy',np.stack(data))
    print('Samples',len(data))


if __name__=='__main__':
    learn()
