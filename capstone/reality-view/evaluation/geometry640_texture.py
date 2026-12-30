"""Depth-gated projective textures from on-board cameras, without reference views."""
import cv2
import numpy as np
from scipy.spatial import cKDTree
from geometry640_scene import F, local, transform
from geometry640_sensors import rgb


def cameras(scans, stream):
    for s in scans:
        s.frames = np.concatenate([rgb(stream.clip,s.t,j) for j in range(6)],1)
        s.focal = stream.K[0,0]


def lookup(scan, vector):
    # Use original JPEG pixels directly, avoiding an intermediate panoramic
    # resample. Return RGB plus an in-frame validity mask.
    x,y,z = vector.T
    angle = np.arctan2(x,y)
    sector = np.rint(angle*(3/np.pi)).astype(np.int32)
    a = sector.astype(F)*(np.pi/3)
    fwd = x*np.sin(a) + y*np.cos(a)
    scale = scan.focal/np.maximum(.1, fwd)
    u = 239.5 + (x*np.cos(a)-y*np.sin(a))*scale
    v = 143.5 - z*scale
    ux = (u+480*(sector%6)).astype(F)
    # cv2.remap has a signed 16-bit dimension limit.
    coords = np.stack([ux,v],1).astype(F)
    chunks = [cv2.remap(scan.frames,chunk[:,None,:],None,cv2.INTER_LINEAR)[:,0]
              for chunk in np.array_split(coords, len(coords)//30000+1)]
    return np.concatenate(chunks), (v>=1)&(v<=286)&(u>=1)&(u<=478)&(fwd>.3)


def source_pose(b,scan,now):
    if now==scan:
        return b['T']
    obj = next((a for a in scan.actors if a['id']==b['id']),None)
    if obj is None:
        return None
    A = obj['transform'].copy()
    if A[:2,0]@b['T'][:2,0]<0:
        A[:2,:2] *= -1
    # Align the measured near face even if prefix length has changed.
    axis = local(scan.origin,A)
    if abs(axis[0]) > abs(axis[1]):
        A[:3,3] -= np.sign(axis[0])*(b['size'][0]-obj['dims'][0])*.5*A[:3,0]
    return A


def patches(b, scans):
    # Collect measured texture samples in a common actor-local frame.
    # A separate, weaker symmetry prior is allowed on side panels only.
    l,w,h=b['size']
    obs,colors=[],[]
    for s in scans[::-1]:
        A=source_pose(b,s,scans[-1])
        if A is None:
            continue
        m=s.dynamic[::2,::2]&s.valid_rgb[::2,::2]
        vec=s.unit[::2,::2][m]*s.range[::2,::2][m,None]
        p=local(vec+s.origin,A)
        keep=(abs(p[:,0])<l*.5+.1)&(abs(p[:,1])<w*.5+.05)&(p[:,2]>.18)&(p[:,2]<h+.04)
        if keep.any():
            rgb,ok=lookup(s,vec[keep])
            obs.append(p[keep][ok])
            colors.append(rgb[ok])
    if any(len(o) for o in obs):
        return cKDTree(np.concatenate(obs)),np.concatenate(colors)


def transfer(p,atlas,mirror=False):
    q=p.copy()
    if mirror:
        q[:,1]*=-1
    tree,colors=atlas
    d,ids=tree.query(q,k=min(4,len(colors)))
    if d.ndim==1:
        d,ids=d[:,None],ids[:,None]
    w=1/(.0007+d*d)
    rgb=(w[...,None]*colors[ids]).sum(1)/w.sum(1,keepdims=True)
    return rgb,d[:,0]


def texture(view, scans, poses, bodies, atlases):
    coverage = np.zeros_like(view.owner)
    mirror_weight=np.zeros_like(view.owner)
    world = view.origin + view.rays*view.z[...,None]
    for j,b in enumerate(bodies):
        mask = view.owner == 16+j
        view.owner[mask] = 3 if b['bike'] else 2
        if not mask.any():
            continue
        p=local(world[mask],b['T'])
        best=np.zeros(len(p),F)
        final=view.image[mask].astype(F)
        normal=np.zeros_like(p)
        l,w,h=b['size']
        # Avoid smearing an end face onto the side or top in another view.
        dims=np.array([l/2,w/2,h],F)
        side=np.abs(p[:,:2])/dims[:2]
        long_end=(side[:,0]>.88) | ((side[:,1]<.61)&(p[:,2]>.57*h))
        axis=np.where(long_end,0,1)
        normal[np.arange(len(p)),axis]=np.sign(p[np.arange(len(p)),axis])
        for scan in scans[::-1]:
            A=source_pose(b,scan,scans[-1])
            if A is None:
                continue
            vec=transform(p,A)-scan.origin
            distance=np.linalg.norm(vec,axis=1)
            uf,vf=scan.sample(vec)
            u=np.rint(uf).astype(int)%scan.range.shape[1]
            v=np.rint(vf).astype(int).clip(0,scan.range.shape[0]-1)
            delta=abs(scan.range[v,u]-distance)
            facing=-np.sum((vec@A[:3,:3])*normal,1)/np.maximum(.01,distance)
            tol=np.minimum(.32,.134+.009*distance)
            ok=(delta<tol)&scan.dynamic[v,u]&(facing>.18)&(vf>=1)&(vf<scan.range.shape[0]-1)
            ok&=(p[:,2]<h-.045)
            confidence=(1-delta/tol)**2*np.maximum(facing,.05)/(1+distance*.045)
            confidence/=1+.025*(scans[-1].t-scan.t)
            choose=ok&(confidence>best)
            if not choose.any():
                continue
            sample,good=lookup(scan,vec[choose])
            use=np.flatnonzero(choose)[good]
            final[use]=sample[good]
            best[use]=confidence[use]
        alpha=np.clip(best*3.8,0,.97)[:,None]
        if atlases[j] is not None and not b['bike']:
            for reflect in (False,True):
                rgb,d=transfer(p,atlases[j],reflect)
                weight=np.clip(1-d/(.135 if reflect else .14),0,1)
                # Exclude sky/ground fringe samples at glancing angles and
                # keep the fitted roof distinct from its measured accessories.
                weight*=np.where(p[:,2]>.92*h,.12,1.)
                weight*=np.where((side[:,1]<.74)&(side[:,0]<.92),.58,1.)
                if b['shape']=='long':
                    weight*=np.where(side[:,1]<.72,.2,1.)
                if reflect:
                    weight*=.61*(side[:,1]>.61)*(side[:,0]<.91)
                use=weight>alpha[:,0]
                if reflect:
                    mirror_weight[mask]=(255*weight*use).astype(np.uint8)
                final[use]=rgb[use]
                alpha[use,0]=weight[use]
        view.image[mask]=np.round(final*alpha+view.image[mask]*(1-alpha)).astype(np.uint8)
        coverage[mask]=(255*alpha[:,0]).astype(np.uint8)*(mirror_weight[mask]==0)
    # For static triangles, prioritize nearby measurements with matching depth.
    mask=(view.owner==7)&(view.z<48)
    if mask.any():
        p=world[mask]
        final=view.image[mask].astype(F)
        best=np.zeros(len(p),F)
        for s,T in zip(scans[::-1],poses[::-1]):
            vec=local(p,T)-s.origin
            uf,vf=s.sample(vec)
            u=np.rint(uf).astype(int)%s.range.shape[1]
            v=np.rint(vf).astype(int).clip(0,s.range.shape[0]-1)
            d=np.linalg.norm(vec,axis=1)
            diff=abs(s.range[v,u]-d)
            tol=.062+.003*d
            score=(1-diff/tol)/(1+.06*d)
            choose=(score>best)&s.surface[v,u]&(vf>1)&(vf<s.range.shape[0]-2)
            if not choose.any():
                continue
            sample,valid=lookup(s,vec[choose])
            use=np.flatnonzero(choose)[valid]
            final[use]=sample[valid]
            best[use]=score[use]
        alpha=np.clip(best*2,0,1)[:,None]
        view.image[mask]=np.round(final*alpha+view.image[mask]*(1-alpha)).astype(np.uint8)
        coverage[mask]=(255*alpha[:,0]).astype(np.uint8)
    return coverage,mirror_weight
