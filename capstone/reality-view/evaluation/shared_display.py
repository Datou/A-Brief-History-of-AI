"""Display-only silhouette cutaway. Takes no simulator labels or actor poses."""
import numpy as np
import cv2
import torch
from shared_model import orbit, features, Backbone, Clip, RV, rays, G, N
from shared_eval import verify, icon, rgb, save, dump, OUT, VAL, TEST, TIMES, ANGLES, LIGHTS, digest, LOCK

def narrow_shafts(labels,height,color):
    # Class 7 mixes signals and lamp posts. Require slender vertical support
    # and leave the top and coloured indicators alone.
    mask=np.zeros_like(labels,bool)
    n,cc,stats,_=cv2.connectedComponentsWithStats((labels==7).astype(np.uint8))
    for k in range(1,n):
        x,y,w,h,count=stats[k]
        if h<3*w or h<20: continue
        region=cc==k
        z=height[region]
        if np.ptp(z)<2.5 or z.min()>.8: continue
        # A truncated post may have no visible top. Protect wider fixtures
        # and bright / saturated pixels rather than assuming a fixed cap.
        widths=region.sum(1)
        column=widths[:,None]<=1.5*np.median(widths[widths>0])
        shaft=column&(np.ptp(color,axis=-1)<.24)&(color.max(-1)<.84)
        mask |= region&shaft
    return mask

def cutaway(raw,labels,height,color,depth,avatar,ego_depth,ground,extra_protect=None,
            clearance=.54,feather=.24):
    # The avatar is depth-tested even with cutaway disabled.
    full=np.isfinite(ego_depth)
    before=np.where((ego_depth<depth)[...,None],avatar,raw)
    front=full&(depth<ego_depth)
    users=np.isin(labels,[2,3,4])
    if extra_protect is not None: users |= extra_protect
    guard=cv2.dilate(users.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11))).astype(bool)
    allowed=(np.isin(labels,[8,9])|narrow_shafts(labels,height,color))&~guard
    overlap=front&allowed
    after=before.copy()
    if overlap.any():
        # Follow the projected avatar silhouette at any zoom. Only peel the
        # components that actually occlude it. Other street furniture stays.
        size=max(cv2.boundingRect(full.astype(np.uint8))[2:])
        radius=max(1,round((clearance+feather)*size))
        outside=cv2.distanceTransform((~full).astype(np.uint8),cv2.DIST_L2,5)
        closest=cv2.dilate(np.where(full,ego_depth,0),np.ones((2*radius+1,)*2,np.uint8))
        candidate=allowed&(depth<closest)&(outside<radius)
        active=np.zeros_like(full)
        for kind in np.unique(labels[overlap]):
            _,cc=cv2.connectedComponents((candidate&(labels==kind)).astype(np.uint8))
            active |= np.isin(cc,np.unique(cc[overlap&(labels==kind)]))&(cc!=0)
        alpha=np.clip((radius-outside)/max(1,feather*size),0,1)
        distance=cv2.distanceTransform((~guard).astype(np.uint8),cv2.DIST_L2,5)
        alpha=(alpha**2*(3-2*alpha)*active*np.minimum(distance/5,1))[...,None]
        fill=np.where(full[...,None],avatar,ground)
        after=np.rint(before*(1-alpha)+fill*alpha).astype(np.uint8)
    changed=np.any(before!=after,axis=2)
    assert not (changed&(~allowed|guard)).any()
    return before,after,dict(covered=int(front.sum()),restored=int(overlap.sum()),
        protected=int(guard.sum()),changed=int(changed.sum()))

def road_fill(raw,attrs,yaw):
    # At very close range no camera sees the pavement. Reconstruct only that
    # footprint with a normalized pull-push pyramid of measured ground colours.
    query=orbit(yaw)
    eye=query[0][:3,3]
    ray=rays(query)
    xyz=eye+ray*((eye[2]-.05)/(-ray[...,2:]).clamp_min(.001))
    near=(xyz[...,:2].norm(dim=-1)<5.5).cpu().numpy()
    valid=attrs[:,:,14]>.5
    foreground=attrs[:,:,13]>.5
    hole=near&~valid
    # Ground validity comes from the sensor, not the external camera.
    # A foreground wall at the orbit pose need not obstruct the sensor.
    support=valid
    base=attrs[:,:,:3]
    guard=foreground|cv2.dilate((attrs[:,:,18]>.5).astype(np.uint8),np.ones((11,11),np.uint8)).astype(bool)
    levels=[np.dstack([base*support[...,None],support.astype(np.float32)])]
    for _ in range(6): levels.append(cv2.pyrDown(levels[-1]))
    interp=levels[-1][:,:,:3]/levels[-1][:,:,3:].clip(1.e-6)
    for level in reversed(levels[:-1]):
        up=cv2.pyrUp(interp,dstsize=(level.shape[1],level.shape[0]))
        interp=level[:,:,:3]+(1-level[:,:,3:])*up
    use=cv2.dilate(hole.astype(np.uint8),np.ones((7,7),np.uint8)).astype(bool)&near
    ground=np.where(hole[...,None],interp,base)
    replacement=np.rint(255*ground).clip(0,255).astype(np.uint8)
    return np.where((use&~guard)[...,None],replacement,raw),replacement

def object_bounds(state):
    """Protect isolated near-field objects even if semantic class or z-buffer misses them."""
    pts=(state['origin']+state['dirs']*state['ranges'][...,None])
    keep=(state['ranges']>0)&(pts[...,2]>.12)&(pts[...,:2].abs().amax(-1)<22)
    p=pts[keep].cpu().numpy()
    cell=.16
    xy=np.floor(p[:,:2]/cell+144).astype(np.int32)
    mask=np.zeros((288,288),np.uint8)
    mask[xy[:,1],xy[:,0]]=1
    _,cc,stats,_=cv2.connectedComponentsWithStats(mask)
    group=cc[xy[:,1],xy[:,0]]
    bounds=[]
    for i,(_,_,w,h,n) in enumerate(stats[1:],1):
        if n<2 or max(w,h)*cell>6.5: continue
        v=p[group==i]
        z=v[:,2].max()
        if z<.45 or z>2.85 or v[:,2].min()>.95: continue
        foot=v[v[:,2]<=v[:,2].min()+.28].copy()
        foot[:,2]=0
        bounds.append(np.vstack((v,foot)))
    # A car can be split into several islands in a single range scan. The
    # shared semantic BEV often bridges the missing middle. Project its occupied
    # region as well, using the measured height, without writing back to it.
    drive=state['drive'][0].cpu().numpy()
    actors=np.isin(drive,[2,3,4]).astype(np.uint8)
    n,ids,stats,_=cv2.connectedComponentsWithStats(actors)
    uv=np.floor(p[:,:2]*np.array([1,-1])/G+N/2).astype(np.int32)
    groups=ids[uv[:,1],uv[:,0]]
    for i in range(1,n):
        v=p[groups==i]
        if len(v)<3: continue
        y,x=np.where(ids==i)
        corners=np.column_stack([x-N/2,N/2-y]).astype(np.float32)*G
        hull=cv2.convexHull(corners).reshape(-1,2)
        xy=np.vstack([hull+G*np.array([u,v],np.float32) for u in (0,1) for v in (-1,0)])
        top=np.percentile(v[:,2],99).clip(.6,3.)
        bounds.append(np.vstack([np.column_stack([xy,np.full(len(xy),h,np.float32)])
                                 for h in (0.,top)]))
    return bounds

def object_guard(bounds,yaw):
    P,f,h,w=orbit(yaw)
    P=P.cpu().numpy()
    mask=np.zeros((h,w),np.uint8)
    for b in bounds:
        q=(b-P[:3,3])@P[:3,:3]
        if q[:,2].min()<.3: continue
        uv=np.rint(q[:,:2]*f/q[:,2:]+[w*.5,h*.5]).astype(np.int32)
        cv2.fillConvexPoly(mask,cv2.convexHull(uv),1)
    return mask.astype(bool)

def draw(raw,x,z,yaw,bounds):
    avatar,ez=icon(yaw)
    attrs=x[:20].permute(1,2,0).cpu().numpy()
    labels=np.rint(attrs[:,:,19]*10).astype(np.uint8)
    corrected,ground=road_fill(raw.cpu().numpy(),attrs,yaw)
    return cutaway(corrected,labels,attrs[:,:,17]*8,attrs[:,:,3:6],
        z.cpu().numpy(),avatar,ez,ground,extra_protect=object_guard(bounds,yaw))

@torch.inference_mode()
def generate():
    dirs,lock=verify()
    net=RV().cuda().eval().to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load(OUT/'rv.pt',weights_only=True)['state'])
    enc=Backbone()
    rows=[]
    for i in (*VAL[:1],*TEST):
        for light in LIGHTS:
            for t in (TIMES[:1] if i in VAL else TIMES):
                state=enc.encode(Clip(dirs[i]),t,light)
                backup=state['drive'].clone()
                bounds=object_bounds(state)
                folder=OUT/'display'/f'{i}-{light}-f{t}'
                folder.mkdir(parents=True,exist_ok=True)
                angles=(37,24,37) if i in VAL else ANGLES
                for j,yaw in enumerate(angles):
                    x,z,dyn=features(state,orbit(yaw))
                    result=rgb(net,x)
                    before,after,stats=draw(result,x,z,yaw,bounds)
                    if i in VAL:
                        if j==0: first=after.copy()
                        if j==1: assert stats['changed']==0
                        if j==2:
                            assert np.abs(first.astype(float)-after).max()<=1
                            continue
                    else:
                        path=OUT/'frozen'/folder.name/f'raw{yaw}.png'
                        error=np.abs(cv2.imread(str(path))[:,:,::-1].astype(float)-result.cpu().numpy())
                        if error.mean()>.05: raise ValueError(f'Inference drift {error.mean()}')
                    files={name:save(folder/f'{name}{yaw}.png',torch.from_numpy(pic)) for name,pic in
                           [('before',before),('after',after)]}
                    rows.append(dict(seed=i,t=t,light=light,yaw=yaw,files=files,**stats))
                assert torch.equal(backup,state['drive'])
        print(i,rows[-1]['covered'],sum(r['restored'] for r in rows if r['seed']==i),flush=True)
    dump(OUT/'ui.json',dict(frozen=digest(LOCK),display=digest(__import__('pathlib').Path(__file__)),rows=rows))

if __name__=='__main__': generate()
