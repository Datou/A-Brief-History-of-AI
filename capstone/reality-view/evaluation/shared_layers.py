"""Experimental second hit rendering. Keep distinct from the pixel-lock regression."""
from shared_display import *
from shared_model import project, cuda
from shared_eval import HERE, clock
from shared_score import sheet
from gap_audit import read
import json

def volume_guard(points,bounds):
    # A point in front of a protected object may belong to a wall. Test in
    # ego coordinates, where a wall and the person behind it are disjoint.
    protected=(points[:,6]>=2)&(points[:,6]<=4)
    if not bounds: return protected
    boxes=cuda(np.stack([[v.min(0),v.max(0)] for v in bounds]))
    for batch in boxes.split(16):
        lo,hi=batch.unbind(1)
        inside=(points[:,None,:3]>=lo-.15)&(points[:,None,:3]<=hi+.15)
        protected |= inside.all(2).any(1)
    return protected

def layers(state,net,yaw,bounds):
    q=orbit(yaw)
    x,z,dyn=features(state,q)
    raw=rgb(net,x)
    attr=x[:20].permute(1,2,0).cpu().numpy()
    labels=np.rint(attr[:,:,19]*10).astype(np.uint8)
    ezrgb,ez=icon(yaw)
    depth=z.cpu().numpy()
    base,_=road_fill(raw.cpu().numpy(),attr,yaw)
    normal=np.where((ez<depth)[...,None],ezrgb,base)
    # The two pole/structure masks only label the front layer.
    shaft=narrow_shafts(labels,attr[:,:,17]*8,attr[:,:,3:6])
    static=(labels>=8)|shaft
    front=np.isfinite(ez)&(depth<ez)&static
    if not front.any(): return normal,normal.copy(),0
    # Project every return, including returns hidden in the first z-buffer.
    points=state['points']
    good,idx,dist=project(points[:,:3],q)
    points=points[good]
    size=max(cv2.boundingRect(np.isfinite(ez).astype(np.uint8))[2:])
    radius=int(np.ceil(.78*size))
    far=cv2.dilate(np.where(np.isfinite(ez),ez,0),np.ones((2*radius+1,)*2,np.uint8))
    outside=cv2.distanceTransform(np.isinf(ez).astype(np.uint8),cv2.DIST_L2,5)
    candidate=static&(depth<far)&(outside<radius)
    count,cc=cv2.connectedComponents(candidate.astype(np.uint8))
    # Fade independently as each connected occluder moves across the silhouette.
    overlap=np.bincount(cc[front],minlength=count).astype(np.float32)
    strength=np.minimum(1,overlap/max(1,np.isfinite(ez).sum()*.02))
    strength[0]=0
    gain=strength[cc]
    cut=gain>0
    region=cv2.dilate(cut.astype(np.uint8),np.ones((9,9),np.uint8))
    same_type=(points[:,6]>=8)|((points[:,6]==7)&cuda(shaft).flatten()[idx].bool())
    hide=same_type&cuda(region).flatten()[idx].bool()&(dist<cuda(far).flatten()[idx])
    protected=volume_guard(points,bounds)
    hide &= ~protected
    assert not (protected&hide).any()
    # A second view-specific depth buffer is never written into the shared scene.
    if not hide.any(): return normal,normal.copy(),0
    x2,z2,_=features(dict(state,points=points[~hide]),q)
    second=rgb(net,x2).cpu().numpy()
    z2=z2.cpu().numpy()
    attr2=x2[:20].permute(1,2,0).cpu().numpy()
    second,_=road_fill(second,attr2,yaw)
    behind=np.where((ez<z2)[...,None],ezrgb,second)
    # Preserve road users already present in the first pass. Resolve the
    # ambiguous part of the exclusion zone by testing its measured depth.
    actor=dyn.cpu().numpy()
    blocked=actor|(np.abs(np.where(np.isfinite(depth),depth,0)-z2)<1.e-4)
    a=np.clip((radius-outside)/max(1,.24*size),0,1)
    a=(a*a*(3-2*a)*gain*~blocked)[...,None]
    out=np.rint(normal*(1-a)+behind*a).astype(np.uint8)
    assert np.array_equal(normal[actor],out[actor])
    return normal,out,int(hide.sum())

@torch.inference_mode()
def run():
    dirs,_=verify()
    net=RV().cuda().eval().to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load(OUT/'rv.pt',weights_only=True)['state'])
    enc=Backbone()
    folder=OUT/'layers'
    folder.mkdir(exist_ok=True)
    for seed,name,t,yaw in [(446804,'ped-extra',55,82),(436702,'ped-check',36,120),(446804,'ped-extra',71,67)]:
        state=enc.encode(Clip(OUT/f'people/stress-{seed}-city'),t,'day')
        drive=state['drive'].clone()
        b,a,n=layers(state,net,yaw,object_bounds(state))
        assert torch.equal(drive,state['drive'])
        path=folder/f'{name}-{t}-{yaw}.png'
        save(path,torch.from_numpy(a))
        stem=OUT/name/f'{t}-{yaw}'
        before=read(str(stem)+'-before.png')
        assert np.abs(b.astype(float)-before).mean()<.05
        ref=OUT/name/str(yaw)/f'truth-with-ego-{t:05}.png'
        sheet(folder/f'compare-{name}-{t}.png',[
            (('Cutaway off',str(stem)+'-before.png'),('Conservative pixel guard',str(stem)+'-after.png')),
            (('Second depth layer',path),('Simulator / physical occlusion',ref))])
        print(seed,t,yaw,n)

if __name__=='__main__': run()
