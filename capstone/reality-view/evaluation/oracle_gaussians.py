"""Evaluation only. Build Gaussians exclusively from logged source RGB and
simulated source geometry. Target images and depth are for scoring only."""
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from gsplat import rasterization
from oracle_capture import BASE, CLIPS, OUT

DEVICE = 'cuda'
torch.set_num_threads(4)
torch.set_grad_enabled(False)


def gpu(x):
    return torch.as_tensor(x, device=DEVICE, dtype=torch.float32)


def read(path):
    return np.array(Image.open(path).convert('RGB'))


def save(path, x):
    Image.fromarray((x.clamp(0,1)*255).round().byte().cpu().numpy()).save(path)


def pose(x):
    return gpu(x).reshape(4,4).T.contiguous()


def grid(h,w,K):
    y,x=torch.meshgrid(torch.arange(h,device=DEVICE)+.5,torch.arange(w,device=DEVICE)+.5,indexing='ij')
    return torch.stack([(x-K[0,2])/K[0,0],(y-K[1,2])/K[1,1],torch.ones_like(y)],-1)


def geometry(zpath,cpath,n):
    z=gpu(read(zpath))
    z=(z[...,0]*256+z[...,1])*.01
    labels=gpu(read(cpath)).long()
    cls=labels[...,0]
    owner=labels[...,1]+256*labels[...,2]
    assert owner.max()<n
    assert ((owner>0)==((cls==2)|(cls==3)|(cls==4)|(cls==6))).all()
    return z,cls,owner


def objects(root):
    return {r['id']:pose(r['world0']) for r in root['objects'][1:]}


def mapping(source,target):
    # Static world has index zero. No target RGB, labels or depth enter this map.
    destinations=objects(target)
    transforms=[gpu(np.eye(4))]
    valid=[True]
    for obj in source['objects'][1:]:
        end=destinations.get(obj['id'])
        valid.append(end is not None)
        transforms.append(end@pose(obj['world0']).inverse() if end is not None else transforms[0])
    return torch.stack(transforms),gpu(valid).bool()


def source_view(d,plan,f,k,root):
    cal=plan['calib'][k]
    assert cal['id']==k
    h,w=cal['h'],cal['w']
    focal=h/2/math.tan(math.radians(cal['fovY']/2))
    K=gpu([[focal,0,w/2],[0,focal,h/2],[0,0,1]])
    C=pose(root['cameras'][k])
    z,cls,idx=geometry(d/f'source-depth-{f:05}-c{k}.png',d/f'source-classes-{f:05}-c{k}.png',len(root['objects']))
    rgb=gpu(read(Path(plan['source_dir'])/f'images/{f:05}_c{k}.jpg'))/255
    rays=grid(h,w,K)
    xyz=rays*z[...,None]
    # A tangent is a one-pixel finite difference. Do not stretch across
    # depth/instance/class boundaries. Fall back to a camera-facing footprint.
    def tangent(axis):
        fallback=torch.zeros_like(xyz)
        fallback[...,1-axis]=z/focal
        sides=[]
        for shift in (1,-1):
            delta=shift*(xyz-xyz.roll(shift,axis))
            ok=(idx==idx.roll(shift,axis))&(cls==cls.roll(shift,axis))
            ok&=(delta[...,2].abs()<(.06+.09*z))&(delta.norm(dim=-1)<3.)
            ok.select(axis,0 if shift==1 else -1).fill_(False)
            sides.append((delta,ok))
        (a,m),(b,n)=sides
        return torch.where((m&n)[...,None],(a+b)*.5,torch.where(m[...,None],a,torch.where(n[...,None],b,fallback)))
    axes=torch.stack([tangent(1),tangent(0)],-1)
    use=(z>.1)&(z<400)&(cls!=8)
    return dict(f=f,k=k,root=root,K=K,C=C,z=z,cls=cls,idx=idx,xyz=xyz[use],axes=axes[use],
                rgb=rgb[use],actor=idx[use],category=cls[use])


def render(views,root,C,K):
    centers=[];covariances=[];colors=[]
    for s in views:
        T,live=mapping(s['root'],root)
        Tc=T@s['C']
        take=live[s['actor']]
        ids=s['actor'][take]
        R=Tc[ids,:3,:3]
        centers.append((R@s['xyz'][take,:,None]).squeeze(-1)+Tc[ids,:3,3])
        axes=(R@s['axes'][take])*.65
        covariances.append(axes@axes.transpose(1,2)+torch.eye(3,device=DEVICE)*.002**2)
        colors.append(torch.cat([s['rgb'][take],(s['category'][take]==2).float()[:,None]],1))
    xyz=torch.cat(centers)
    out,a,_=rasterization(xyz,None,None,xyz.new_full((len(xyz),),.97),torch.cat(colors),
                          C.inverse()[None],K[None],640,360,covars=torch.cat(covariances),
                          near_plane=.2,far_plane=200.,packed=False,render_mode='RGB+ED')
    # A fixed dark background exposes missing surfaces. No target sky or inpainting.
    alpha=a[0,:,:,0]
    return dict(rgb=out[0,:,:,:3]+(1-alpha[...,None])*gpu([.065,.078,.105]),
                alpha=alpha,depth=out[0,:,:,-1],vehicle=out[0,:,:,3],count=len(xyz))


def visibility(views,root,C,K,z,cls,idx):
    # Inverse test independent of GS coverage. Backproject the target surface,
    # compensate each rigid root, test its projected depth against source z.
    world=(grid(360,640,K)*z[...,None])@C[:3,:3].T+C[:3,3]
    err=torch.full_like(z,float('inf'))
    for s in views:
        T,live=mapping(root,s['root'])
        V=s['C'].inverse()@T
        p=(V[idx,:3,:3]@world[...,None]).squeeze(-1)+V[idx,:3,3]
        uv=p@s['K'].T
        uv=uv[...,:2]/p[...,2:].clamp_min(.01)
        h,w=s['z'].shape
        good=(p[...,2]>.1)&(p[...,2]<400)&live[idx]&(z<400)&(cls!=8)
        good&=(uv[...,0]>=0)&(uv[...,0]<w)&(uv[...,1]>=0)&(uv[...,1]<h)
        # Nearest pixel for the occlusion test. Compare object IDs across times.
        u,v=uv.long().unbind(-1)
        u=u.clamp(0,w-1);v=v.clamp(0,h-1)
        index={r['id']:i for i,r in enumerate(s['root']['objects'][1:],1)}
        table=torch.tensor([0]+[index.get(r['id'],-1) for r in root['objects'][1:]],device=DEVICE)
        good&=(s['idx'][v,u]==table[idx])&(s['cls'][v,u]==cls)
        difference=(s['z'][v,u]-p[...,2]).abs()
        # The tolerance grows with distance to accommodate quantized slant depth.
        normalized=difference/(.05+.02*p[...,2].clamp_min(0))
        err=torch.minimum(err,normalized.masked_fill(~good,float('inf')))
    return err

def score(d,frame,views,root,C,K,output,tag):
    z,cls,idx=geometry(d/f'depth-{frame:05}.png',d/f'visible-{frame:05}.png',len(root['objects']))
    truth=gpu(read(d/f'truth-{frame:05}.png'))/255
    err=visibility(views,root,C,K,z,cls,idx)
    supported=err<=1
    opaque=output['alpha']>=.5
    close=opaque&((output['depth']-z).abs()<.1+.02*z)
    car=output['vehicle']>=.5
    non_sky=(cls!=8)&(z<400)
    groups={'non_sky':non_sky,'car':cls==2,'ground':cls==1,'building':cls==7,
            'pedestrian':cls==4,'motorcycle':cls==3}
    row=dict(frame=frame,mode=tag,gaussians=output['count'])
    for key,mask in groups.items():
        if not mask.any():continue
        def mean(t,m=mask):
            return float(t[m].float().mean()) if m.any() else None
        row[key]=dict(pixels=int(mask.sum()),supported=mean(supported),strict=mean(err<=.5),
                      loose=mean(err<=2),covered=mean(opaque),depth_ok=mean(close),
                      depth_ok_if_supported=mean(close,mask&supported),
                      rgb_l1_supported=mean((output['rgb']-truth).abs(),mask&supported))
    row['car']['iou']=float((car&(cls==2)).sum()/(car|(cls==2)).sum())
    row['car']['recall']=float(car[cls==2].float().mean())
    row['car']['alpha_mean']=float(output['vehicle'][cls==2].mean())
    row['car']['precision']=float((cls[car]==2).float().mean())
    row['vehicles']={}
    for i in idx[cls==2].unique().tolist():
        name=root['objects'][i]['id']
        src=sum(int((s['actor']==j).sum()) for s in views
                for j,obj in enumerate(s['root']['objects'][1:],1) if obj['id']==name)
        m=idx==i
        row['vehicles'][name]=dict(source_pixels=src,target_pixels=int(m.sum()),
                                  supported=int(supported[m].sum()),depth_ok=int(close[m].sum()))
    assert sum(v['target_pixels'] for v in row['vehicles'].values())==row['car']['pixels']
    if tag=='past11':
        np.save(d/f'past11-supported-{frame:05}.npy',supported.cpu().numpy())
    if tag=='past11' or frame==6:
        # Blue = supported, orange = no match, dark = sky.
        image=torch.where(non_sky[...,None],torch.where(supported[...,None],gpu([.24,.66,.86]),gpu([1,.58,.21])),gpu([.065,.078,.105]))
        if tag=='past11':
            save(d/f'support-{frame:05}.png',image)
        if frame==6:
            save(d/f'{tag}-support.png',image)
            save(d/f'{tag}-alpha.png',output['alpha'])
    return row


def run(clip):
    d=OUT/clip
    plan=json.loads((d/'plan.json').read_text())
    assert plan['trace_instances'] and plan['evaluation_only']
    frozen=BASE/(clip+'-f5')
    original=json.loads((frozen/'replay-plan.json').read_text())
    assert plan['frames'][2:]==original['frames'] and plan['K']==original['K']
    checks=json.loads((d/'render-checks.json').read_text())['checks']
    assert len(checks)==6 and max(max(x['pose_max_error'],x['intrinsic_max_error']) for x in checks)<1e-5
    roots={f:json.loads((d/f'roots-{f:05}.json').read_text()) for f in range(4,10)}
    delta=[]
    for f in range(4,10):
        for k in range(6):
            a=read(Path(plan['source_dir'])/f'images/{f:05}_c{k}.jpg')
            b=read(d/f'source-{f:05}-c{k}.jpg')
            delta.append(float(abs(a.astype(float)-b).mean()/255))
    assert max(delta)<.01
    past=[source_view(d,plan,f,k,roots[f]) for f in (4,5) for k in range(6) if (f,k)!=(5,5)]
    K=gpu(plan['K'])
    results=[]
    for item in plan['frames'][2:]:
        f=item['frame']
        C=gpu(item['c2world0'])
        current=[source_view(d,plan,f,k,roots[f]) for k in range(6)]
        for tag,views in [('past11',past),('now6',current)]:
            output=render(views,roots[f],C,K)
            save(d/f'{tag}-{f:05}.png',output['rgb'])
            assert np.array_equal(read(d/f'truth-{f:05}.png'),read(frozen/f'truth-{f:05}.png'))
            row=score(d,f,views,roots[f],C,K,output,tag)
            results.append(row)
            print(clip,tag,f,[(k,round(row[k]['supported'],3),round(row[k]['depth_ok'],3)) for k in ('ground','car','building')],flush=True)
    summary={}
    for mode in ('past11','now6'):
        group=[r for r in results if r['mode']==mode]
        summary[mode]={}
        for key in ['non_sky','ground','car','building','pedestrian','motorcycle']:
            rows=[r[key] for r in group if key in r]
            if rows:
                summary[mode][key]={k:float(np.mean(vals)) for k in rows[0] if (vals:=[r[k] for r in rows if r[k] is not None])}
    (d/'scores.json').write_text(json.dumps(dict(source_max_l1=max(delta),evaluation_only=True,
        source_mean_l1=float(np.mean(delta)),summary=summary,frames=results),indent=2,allow_nan=False))


if __name__=='__main__':
    for clip in CLIPS:
        run(clip)
