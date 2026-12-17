"""Optional static surfels for causal-v3, using only the input sensor prefix.

Build in world0. Keep the neural road, actors and sky/far heads unchanged.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F


def rotation_quaternion(basis):
    """Proper rotation matrix to scalar-first unit quaternion, largest pivot."""
    a,b,c,d,e,f,g,h,i=basis.flatten(1).unbind(1)
    m=torch.stack([1+a+e+i,h-f,c-g,d-b,
                   h-f,1+a-e-i,b+d,c+g,
                   c-g,b+d,1-a+e-i,f+h,
                   d-b,c+g,f+h,1-a-e+i],dim=1).reshape(-1,4,4)
    index=m.diagonal(dim1=1,dim2=2).argmax(1)
    return F.normalize(m[torch.arange(len(m),device=m.device),index],dim=1)


def _axes(xyz,unit,valid,spacing,axis):
    # Prefer the smaller one-sided jump at silhouettes. Never wrap elevation
    # or connect the independently sampled core/wide LiDAR bands.
    def difference(x,shift):
        return (x-x.roll(shift,axis))*shift
    left,right=(difference(xyz,s) for s in (1,-1))
    left_ok,right_ok=(valid.roll(s,axis) for s in (1,-1))
    if axis==0:
        left_ok[0]=False
        right_ok[-1]=False
    limit=.04+4*spacing
    dl,dr=left.norm(dim=-1),right.norm(dim=-1)
    left_ok &= dl<limit
    right_ok &= dr<limit
    mean=(left+right)*.5
    use_mean=left_ok & right_ok & ((left-right).norm(dim=-1)<spacing+.025)
    best=torch.where((left_ok & (~right_ok | (dl<dr)))[...,None],left,right)
    fallback=F.normalize(difference(unit,1)+difference(unit,-1),dim=-1)
    if axis==0:
        fallback[0]=F.normalize(unit[1]-unit[0],dim=-1)
        fallback[-1]=F.normalize(unit[-1]-unit[-2],dim=-1)
    return torch.where(use_mean[...,None],mean,
                       torch.where((left_ok|right_ok)[...,None],best,fallback*spacing[...,None]))


def _footprints(xyz,unit,keep,dist,lo,hi):
    step_x=dist*(2*math.pi/dist.shape[1])*unit[...,:2].norm(dim=-1)
    step_y=dist*(math.radians(hi-lo)/(dist.shape[0]-1))
    u=_axes(xyz,unit,keep,step_x,1)[keep]
    v=_axes(xyz,unit,keep,step_y,0)[keep]
    # Orthonormalize the scan tangents, keeping a thin normal axis.
    x=F.normalize(u,dim=1)
    n=F.normalize(torch.linalg.cross(x,v),dim=1)
    y=torch.linalg.cross(n,x)
    R=torch.stack([x,y,n],dim=-1)
    sx=torch.sqrt(u.square().sum(1)+(v*x).sum(1).square())
    sy=(v*y).sum(1).abs()
    thickness=(.005+dist[keep]*.0006).clamp_max(.05)
    scales=torch.stack([(.77*sx).clamp(.012,.85),(.77*sy).clamp(.012,.85),thickness],1)
    return R,scales


def _sample_colors(data,points):
    # Project the current static scan into the 11 allowed images. Use the
    # previous frame when a current camera is held out, with a depth test.
    V=data['source_view']
    cam=points@V[:,:3,:3].transpose(1,2)+V[:,None,:3,3]
    z=cam[...,2]
    q=cam@data['source_K'].T
    uv=q[...,:2]/z[...,None].clamp_min(.01)
    w,h=data['width'],data['height']
    u,v=uv.floor().long().unbind(-1)
    valid=(z>.25)&(u>=0)&(u<w)&(v>=0)&(v<h)
    pixel=v.clamp(0,h-1)*w+u.clamp(0,w-1)
    depth=z.new_full((len(V),h*w),torch.inf)
    depth.scatter_reduce_(1,pixel,z.masked_fill(~valid,torch.inf),reduce='amin')
    valid &= z<=depth.gather(1,pixel)+.06+.01*z
    fresh=data['source_frames']==data['source_frames'].max()
    score=z/cam.norm(dim=-1).clamp_min(.01)+fresh[:,None]*.3
    score,row=score.masked_fill(~valid,-torch.inf).max(0)
    col=torch.arange(len(points),device=z.device)
    rgb=data['source_image'][row,v[row,col].clamp(0,h-1),u[row,col].clamp(0,w-1)].float()/255
    return rgb,score.isfinite(),fresh[row]


def _bridge(world,keep,layer):
    """Interpolate grazing vertical panels only across locally collinear rays.
    Require a third ray in the same row AND support in adjacent scan rings.
    """
    p=world
    link=keep & keep.roll(-1,1)
    delta=p.roll(-1,1)-p
    xy=delta[...,:2]
    length=xy.norm(dim=-1)
    direction=F.normalize(xy,dim=-1)
    link &= (length>.12)&(length<3.6)&(p[...,2]>.35)
    adjacent=link&link.roll(1,1)&((direction*direction.roll(1,1)).sum(-1)>.985)
    valid=adjacent|adjacent.roll(-1,1)
    # Do not bridge between disjoint columns that happen to be aligned in one ring.
    similar=valid[1:]&valid[:-1]&((p[1:,:,:2]-p[:-1,:,:2]).norm(dim=-1)<.12)
    vertical=torch.zeros_like(keep)
    vertical[1:] |= similar
    vertical[:-1] |= similar
    ids=keep.long().flatten().cumsum(0).reshape_as(keep)-1
    good=vertical&(length>.19)
    if not good.any():
        return layer
    left=ids[good]
    right=ids.roll(-1,1)[good]
    step_count=(length[good]/.115).ceil().long()
    count=step_count-1
    j=torch.repeat_interleave(torch.arange(len(count),device=p.device),count)
    t=((torch.arange(len(j),device=p.device)-(count.cumsum(0)-count)[j]+1)/step_count[j])[:,None]
    a,b=left[j],right[j]
    def interp(key):
        return torch.lerp(layer[key][a],layer[key][b],t)
    horizontal=direction[good][j]
    zero=torch.zeros_like(t)
    x=torch.cat([horizontal,zero],1)
    y=torch.cat([zero,zero,torch.ones_like(t)],1)
    basis=torch.stack([x,y,torch.linalg.cross(x,y)],2)
    scales=torch.stack([.83*length[good][j]/step_count[j],
                        interp('scales')[:,1].clamp(.025,.22),
                        torch.full_like(t[:,0],.012)],1)
    extra=dict(means=interp('means'),colors=interp('colors'),quats=rotation_quaternion(basis),
               scales=scales,opacities=layer['opacities'][a],group=layer['group'][a],prior=layer['prior'][a])
    return {k:torch.cat([v,extra[k]]) for k,v in layer.items()}


@torch.no_grad()
def static_surfels(stream,data,frame,*,bridge=False):
    """Full-resolution ray grid. No future scans or held-out image reads."""
    assert int(data['source_frames'].max())==frame
    clip=stream.clip
    lidar=clip.lidar
    # Identical decoding to Clip.points, retaining the empty ray slots.
    device=data['transform'].device
    dist=torch.as_tensor(clip.range_image(frame).astype(np.float32),device=device)*(lidar['range']/65535.)
    unit=torch.as_tensor(clip.tab,dtype=torch.float32,device=device)
    origin=dist.new_tensor([0.,lidar['mountAhead'],lidar['mountHeight']])
    xyz=unit*dist[...,None]+origin
    ego=data['transform'][1]
    world=xyz@ego[:3,:3].T+ego[:3,3]
    elevated=(dist>1)&(xyz[...,2]>.23)
    points=world[elevated]
    static=torch.ones(len(points),dtype=torch.bool,device=device)
    for j in range(2,len(data['kind'])):
        pose=data['transform'][j]
        local=(points-pose[:3,3])@pose[:3,:3]
        size=data['dims'][j]
        static &= ~((local[:,:2].abs()<size[:2]*.5+.12).all(1)&(local[:,2]<size[2]+.2))
    rgb,visible,fresh=_sample_colors(data,points)
    keep=elevated.clone()
    keep[elevated]=visible&static
    bands=[(clip.nch,*lidar['verticalFovDeg'])] if lidar.get('verticalFovDeg') else [
        (lidar['core'],-14,4),(lidar.get('wide',0),-30,10)]
    start=0
    footprints=[]
    for count,low,high in bands:
        if count:
            sl=slice(start,start+count)
            footprints.append(_footprints(xyz[sl],unit[sl],keep[sl],dist[sl],low,high))
            start+=count
    assert start==clip.nch
    R=ego[:3,:3]@torch.cat([p[0] for p in footprints])
    scales=torch.cat([p[1] for p in footprints])
    centers=world[keep]
    n=len(centers)
    layer=dict(means=centers,colors=rgb[visible&static],quats=rotation_quaternion(R),
               scales=scales,opacities=dist.new_full((n,),.985),
               group=torch.zeros(n,device=device,dtype=torch.long),
               prior=torch.zeros(n,device=device,dtype=torch.bool))
    counts=dict(elevated=len(points),static=n,previous_color=int((visible&static&~fresh).sum()),
                old_static=len(data['context_xyz']))
    if bridge:
        layer=_bridge(world,keep,layer)
        counts['interpolated']=len(layer['means'])-n
    return layer,counts


def replace_context(g,data,layer):
    """Replace the old fixed context only, after the unmodified network forward."""
    n=len(data['context_xyz'])
    assert torch.equal(g['means'][:n],data['context_xyz'])
    return dict(g,**{k:torch.cat([v,g[k][n:]]) for k,v in layer.items()})


def replace_facades(g,data,layer):
    """Limit replacement to columns with nearby tall returns. Keep the original
    low context elsewhere to avoid overwriting road users with dense clutter.
    """
    n=len(data['context_xyz'])
    points=layer['means']
    # Shared 0.4 m cells in a 320 m square, extended one cell on either side.
    def cells(xyz):
        return ((xyz[:,:2]-data['transform'][1,:2,3])/.4+400).floor().long().clamp(0,799)
    occupied=points.new_zeros((1,1,800,800))
    x,y=cells(points[points[:,2]>2.6]).unbind(1)
    occupied[0,0,y,x]=1
    columns=F.max_pool2d(occupied,3,1,1)[0,0].bool()
    def tall(xyz):
        x,y=cells(xyz).unbind(1)
        return columns[y,x]
    dense=tall(points)
    retain=~tall(g['means'][:n])
    mixed={k:torch.cat([g[k][:n][retain],v[dense]]) for k,v in layer.items()}
    return replace_context(g,data,mixed)
