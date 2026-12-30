"""Four-frame conditional pixel MeanFlow with prefix-only geometry warm start.

No pretrained codec/weights. Future RGB is a LOSS target, never conditioning.
Camera motion uses current CAN extrapolation, actors current prefix velocities.
This forecasts at native log Hz; it is not evidence of learned 36Hz motion.
"""
import torch
from torch import nn
from torch.nn import functional as F
from model import render

VERSION='causal-pixel-meanflow-v1'
ENDPOINT_VERSION='causal-pixel-meanflow-endpoint-v2'


def future_transforms(data,seconds):
    speed,yaw_rate=data['can'];angle=yaw_rate*seconds;distance=speed*seconds
    local=torch.eye(4,device=speed.device);c,s=angle.cos(),angle.sin()
    local[0,0]=c;local[0,1]=-s;local[1,0]=s;local[1,1]=c
    local[0,3]=-(angle/2).sin()*distance;local[1,3]=(angle/2).cos()*distance
    ego=data['transform'][1]@local
    transforms=data['transform'].clone();transforms[2:,:2,3]+=data['actor_velocity'][2:]*seconds
    return ego,transforms


def forward_warp(colors,world,owner,old_transforms,new_transforms,view,K,valid,height,width):
    local=torch.einsum('nij,nj->ni',old_transforms[owner,:3,:3].transpose(1,2),world-old_transforms[owner,:3,3])
    world=torch.einsum('nij,nj->ni',new_transforms[owner,:3,:3],local)+new_transforms[owner,:3,3]
    camera=world@view[:3,:3].T+view[:3,3];uv=camera@K.T
    uv=uv[:,:2]/camera[:,2:].clamp_min(1e-6)
    ok=valid&(camera[:,2]>.2)&(uv[:,0]>=0)&(uv[:,0]<width)&(uv[:,1]>=0)&(uv[:,1]<height)
    ids=ok.nonzero()[:,0];pixel=uv[ids,1].long()*width+uv[ids,0].long()
    depth=world.new_full((height*width,),float('inf'))
    depth.scatter_reduce_(0,pixel,camera[ids,2],reduce='amin')
    take=(camera[ids,2]-depth[pixel]).abs()<1e-4;ids,pixel=ids[take],pixel[take]
    output=world.new_zeros((height*width,3));count=world.new_zeros(height*width)
    output.index_add_(0,pixel,colors[ids]);count.index_add_(0,pixel,torch.ones_like(pixel,dtype=world.dtype))
    return (output/count.clamp_min(1)[:,None]).reshape(height,width,3),(count>0).reshape(height,width,1).float()


@torch.no_grad()
def _sample_multiview(world, data, *, prefer_index=None):
    """Select the sharpest valid RGB observation for each world point.

    The old proxy used only one source camera.  This keeps the source images
    causal, but lets the camera with the best forward-facing angle provide the
    texture.  A hard confidence winner is intentional here because averaging
    views with different occlusions produces the same blur seen in the proxy.
    """
    n = world.shape[0]
    device = world.device
    best_score = world.new_full((n,), -1.)
    best_rgb = world.new_zeros((n, 3))
    images = data['source_image']
    source_views = data['source_view']
    source_h, source_w = images.shape[1:3]
    K = data['source_K'].to(device)
    for i in range(len(images)):
        view = source_views[i]
        camera = world @ view[:3, :3].T + view[:3, 3]
        z = camera[:, 2]
        uv = camera @ K.T
        uv = uv[:, :2] / z[:, None].clamp_min(1e-6)
        ok = (z > .2) & (uv[:, 0] >= 0) & (uv[:, 0] < source_w) & \
             (uv[:, 1] >= 0) & (uv[:, 1] < source_h)
        if not ok.any():
            continue
        center = torch.linalg.inv(view)[:3, 3]
        direction = F.normalize(world - center, dim=-1)
        forward = torch.linalg.inv(view)[:3, 2]
        facing = (direction * forward).sum(-1).clamp_min(0.)
        distance = (world - center).norm(dim=-1).clamp_min(1.)
        score = facing.square() / distance.sqrt()
        if prefer_index is not None and i == prefer_index:
            score = score + .08
        score = torch.where(ok, score, score.new_full((), -1.))
        grid = torch.stack((uv[:, 0] / max(source_w - 1, 1) * 2 - 1,
                            uv[:, 1] / max(source_h - 1, 1) * 2 - 1), -1)
        sampled = F.grid_sample(images[i].permute(2, 0, 1)[None].float() / 255.,
                                grid[None, None], mode='bilinear',
                                padding_mode='zeros', align_corners=True)[0, :, 0].T
        take = score > best_score
        best_score[take] = score[take]
        best_rgb[take] = sampled[take]
    return best_rgb, best_score > 0


def _ground_texture(view, K, height, width, data, ground_weight):
    """Project a target camera onto the fitted local LiDAR ground plane."""
    plane = data.get('ground_plane')
    if plane is None:
        return None, None
    plane = plane.to(view.device)
    normal, offset = plane[:3], plane[3]
    inv_view = torch.linalg.inv(view)
    y, x = torch.meshgrid(torch.arange(height, device=view.device) + .5,
                          torch.arange(width, device=view.device) + .5,
                          indexing='ij')
    rays = torch.stack(((x - K[0, 2]) / K[0, 0],
                        (y - K[1, 2]) / K[1, 1],
                        torch.ones_like(x)), -1)
    directions = F.normalize(rays @ inv_view[:3, :3].T, dim=-1)
    origin = inv_view[:3, 3]
    denominator = directions @ normal
    safe_denominator = torch.where(denominator.abs() < .02,
                                   denominator.sign() * denominator.new_tensor(.02),
                                   denominator)
    distance = -(origin @ normal + offset) / safe_denominator
    points = origin + distance[..., None] * directions
    # The useful new evidence is the near-ego road strip.  Farther road pixels
    # are already covered by the Gaussian surface and can be harmed by a
    # grazing-angle planar projection.
    valid = (denominator < -.02) & (distance > .2) & (distance < 35.)
    valid &= (ground_weight > .15)
    valid &= (y >= height * .72)
    rgb, support = _sample_multiview(points.reshape(-1, 3), data)
    valid = valid.reshape(-1) & support
    return rgb.reshape(height, width, 3), valid.reshape(height, width, 1)


def conditions(model,data,cam,frames=4,height=192,width=320,camera_override=None,
               multi_view=False, ground_plane=False):
    g,aux=model(data);K=data['K'].clone();K[0]*=width/data['width'];K[1]*=height/data['height']
    c2e=data['c2e'][cam] if camera_override is None else camera_override[0]
    if camera_override is not None:
        K=camera_override[1].clone();K[0]*=width/640;K[1]*=height/360
    previous=((data['source_cameras']==cam)&(data['source_frames']<data['source_frames'].max())).nonzero()[:,0]
    assert len(previous)
    old=previous[-1];old_view=data['source_view'][old];old_pose=old_view.inverse();old_T=data['source_transform'][old]
    # Previous source image keeps its own real intrinsics even for a chase target.
    old_K=data['source_K'].clone();old_K[0]*=width/data['width'];old_K[1]*=height/data['height']
    old_data=dict(data,K=old_K,width=width,height=height,transform=old_T)
    prev_g=dict(g,opacities=g['opacities']*data['source_alive'][old,g['group']])
    prediction=render(prev_g,old_data,dict(view=old_view))
    depth=prediction[1].reshape(-1);valid=(prediction[2].reshape(-1)>.5)&(depth>.2)&(depth<200)
    y,x=torch.meshgrid(torch.arange(height,device=depth.device)+.5,torch.arange(width,device=depth.device)+.5,indexing='ij')
    rays=torch.stack([(x-old_K[0,2])/old_K[0,0],(y-old_K[1,2])/old_K[1,1],torch.ones_like(x)],-1).reshape(-1,3)
    world=(rays*depth[:,None])@old_pose[:3,:3].T+old_pose[:3,3]
    owner=torch.zeros(len(world),device=depth.device,dtype=torch.long);best=depth.new_full(depth.shape,float('inf'))
    for group in range(2,len(data['kind'])):
        local=(world-old_T[group,:3,3])@old_T[group,:3,:3]
        inside=(local[:,0].abs()<data['dims'][group,0]/2+.1)&(local[:,1].abs()<data['dims'][group,1]/2+.1)&(local[:,2]>0)&(local[:,2]<data['dims'][group,2]+.2)
        distance=local[:,:2].square().sum(-1);take=inside&(distance<best);owner[take]=group;best[take]=distance[take]
    previous_rgb=F.interpolate(data['source_image'][old].permute(2,0,1)[None].float()/255,(height,width),mode='bilinear',align_corners=False)[0].permute(1,2,0).reshape(-1,3)
    if multi_view:
        fused, support = _sample_multiview(world, data, prefer_index=old)
        previous_rgb = torch.where(support[:, None], fused, previous_rgb)
    coarse=[];warps=[];masks=[];times=[];protected=[]
    for step in range(1,frames+1):
        seconds=step*data['dt'];ego,transforms=future_transforms(data,seconds);view=(ego@c2e).inverse()
        future=dict(data,K=K,width=width,height=height,transform=transforms)
        coarse_rgb, _, _, ownership = render(g,future,dict(view=view))
        # Keep a semantic safety map beside the RGB condition.  The painter
        # may improve road/building appearance, but it must not redraw a
        # measured or fitted traffic actor from pixel statistics alone.
        actor_support = ownership[..., 1:4].sum(-1, keepdim=True).clamp(0., 1.)
        if ground_plane:
            ground_weight = ownership[..., 0].clamp(0., 1.)
            texture, support = _ground_texture(view, K, height, width, data, ground_weight)
            if texture is not None:
                coarse_rgb = torch.where(support, .60 * texture + .40 * coarse_rgb, coarse_rgb)
        coarse.append(coarse_rgb)
        protected.append(actor_support)
        warp,mask=forward_warp(previous_rgb,world,owner,old_T,transforms,view,K,valid,height,width)
        warps.append(warp);masks.append(mask);times.append(seconds)
    rays=torch.stack([(x-K[0,2])/K[0,0],(y-K[1,2])/K[1,1],torch.ones_like(x)],-1)@c2e[:3,:3].T
    rays=F.normalize(rays,dim=-1)
    origins=c2e[:3,3].expand_as(rays)/20
    spatial=torch.cat([rays,origins],-1).permute(2,0,1)[None]
    global_condition=torch.cat([aux['global_feature'],c2e[:3,:3].reshape(-1),c2e[:3,3]/20,data['can']/data['can'].new_tensor([20.,1.])])[None]
    return dict(coarse=torch.stack(coarse).permute(0,3,1,2)[None],warp=torch.stack(warps).permute(0,3,1,2)[None],
                mask=torch.stack(masks).permute(0,3,1,2)[None],spatial=spatial,context=global_condition,
                times=depth.new_tensor(times)[None],
                protected=torch.stack(protected).permute(0,3,1,2)[None])


def inject_student_geometry(condition, student_rgb, student_confidence=None,
                            blend=0.85):
    """Use a causal geometry student's RGB surface as Painter's coarse prior.

    The student is allowed to replace the rendered coarse surface only where
    its confidence is high.  The remaining pixels stay on the original
    renderer, which keeps this adapter compatible with existing Painter
    checkpoints.  Depth and owner are retained on the condition for later
    geometry-aware Painter variants.
    """
    coarse = condition['coarse']
    if student_rgb.ndim == 4:
        student_rgb = student_rgb[:, None]
    student_rgb = F.interpolate(student_rgb.flatten(0, 1), size=coarse.shape[-2:],
                                mode='bilinear', align_corners=False).view(
                                    student_rgb.shape[0], student_rgb.shape[1],
                                    student_rgb.shape[2], coarse.shape[-2], coarse.shape[-1])
    if student_rgb.shape[1] == 1:
        student_rgb = student_rgb.expand(-1, coarse.shape[1], -1, -1, -1)
    if student_confidence is None:
        weight = coarse.new_full((coarse.shape[0], coarse.shape[1], 1,
                                  coarse.shape[-2], coarse.shape[-1]), blend)
    else:
        conf = student_confidence
        if conf.ndim == 4:
            conf = conf[:, None]
        conf = F.interpolate(conf.flatten(0, 1), size=coarse.shape[-2:],
                             mode='bilinear', align_corners=False).view(
                                 conf.shape[0], conf.shape[1], conf.shape[2],
                                 coarse.shape[-2], coarse.shape[-1])
        if conf.shape[1] == 1:
            conf = conf.expand(-1, coarse.shape[1], -1, -1, -1)
        weight = (blend * conf).clamp(0, 1)
    out = dict(condition)
    out['coarse'] = (coarse * (1 - weight) + student_rgb * weight).clamp(0, 1)
    out['student_confidence'] = weight
    return out


class Painter(nn.Module):
    def __init__(self,context_dim=302,width=64):
        super().__init__();self.config=dict(context_dim=context_dim,width=width)
        def block(a,b):return nn.Sequential(nn.Conv3d(a,b,3,padding=1),nn.GroupNorm(4,b),nn.SiLU())
        self.first=block(16,width);self.down=nn.Conv3d(width,width*2,(1,3,3),stride=(1,2,2),padding=(0,1,1))
        self.middle=block(width*2,width*2)
        self.film=nn.Sequential(nn.Linear(context_dim+3,128),nn.SiLU(),nn.Linear(128,width*4))
        self.last=block(width*3,width);self.out=nn.Conv3d(width,3,1)
        nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)

    def forward(self,z,r,t,condition):
        b,f,_,h,w=z.shape
        spatial=condition['spatial'][:,None].expand(-1,f,-1,-1,-1)
        joined=torch.cat([z,condition['coarse'],condition['warp'],condition['mask'],spatial],2).transpose(1,2)
        first=self.first(joined);hidden=self.middle(self.down(first))
        context=condition['context'][:,None].expand(-1,f,-1)
        time=torch.stack([r[:,None].expand(-1,f),t[:,None].expand(-1,f),condition['times']],-1)
        scale,bias=self.film(torch.cat([context,time],-1)).chunk(2,-1)
        hidden=hidden*(1+.1*scale.transpose(1,2)[... ,None,None])+.1*bias.transpose(1,2)[...,None,None]
        hidden=F.interpolate(hidden,size=(f,h,w),mode='nearest')
        return self.out(self.last(torch.cat([hidden,first],1))).transpose(1,2)


def warm_start(condition,generator):
    noise=torch.randn(condition['coarse'].shape,device=condition['coarse'].device,generator=generator)
    mask=condition['mask']
    return mask*(condition['warp']+.1*noise)+(1-mask)*(condition['coarse']+.5*noise)


def meanflow_loss(model,condition,target,generator,kind=None):
    b=len(target);start=warm_start(condition,generator)
    t=.1+.9*torch.rand(b,device=target.device,generator=generator)
    r=torch.rand(b,device=target.device,generator=generator)*t
    shape=(-1,1,1,1,1);z=(1-t.view(shape))*target+t.view(shape)*start;velocity=start-target
    def function(z,r,t):return model(z,r,t,condition)
    predicted,derivative=torch.func.jvp(function,(z,r,t),(velocity,torch.zeros_like(r),torch.ones_like(t)))
    desired=(velocity-(t-r).view(shape)*derivative).detach()
    flow=(predicted-desired).square().mean()
    # Endpoint reconstruction uses r=0; never treat a random-r jump as denoising to 0.
    estimate=z-t.view(shape)*model(z,torch.zeros_like(r),t,condition)
    rgb=(estimate-target).abs().mean()
    edge=.5*(((estimate[...,1:]-estimate[...,:-1])-(target[...,1:]-target[...,:-1])).abs().mean()
             +((estimate[... ,1:,:]-estimate[...,:-1,:])-(target[...,1:,:]-target[...,:-1,:])).abs().mean())
    temporal=((estimate[:,1:]-estimate[:,:-1])-(target[:,1:]-target[:,:-1])).abs().mean()
    loss=flow+.25*rgb+.1*edge+.1*temporal
    values=dict(meanflow=float(flow.detach()),rgb_l1=float(rgb.detach()),edge_l1=float(edge.detach()),temporal_l1=float(temporal.detach()))
    if kind is not None:
        error=(estimate-target).abs().mean(2)
        for cls,name,weight in [(1,'ground',1.),(2,'vehicle',3.),(3,'motorcycle',3.),(4,'pedestrian',3.)]:
            mask=kind==cls
            if mask.any():
                value=error[mask].mean();loss=loss+.15*weight*value;values[name+'_l1']=float(value.detach())
    return loss,values


@torch.no_grad()
def sample(model,condition,seed=0,steps=1,residual_weight=.25):
    generator=torch.Generator(device=condition['coarse'].device).manual_seed(seed)
    start=warm_start(condition,generator);b=len(start)
    if steps <= 1:
        endpoint=(start-model(start,torch.zeros(b,device=start.device),torch.ones(b,device=start.device),condition)).clamp(0,1)
        delta=endpoint-condition['coarse']
        protected=condition.get('protected')
        if protected is not None:
            delta=delta*(1-.92*protected)
        return (condition['coarse'] + residual_weight * delta).clamp(0,1)
    # MeanFlow is trained on z(t)=(1-t)*target+t*start.  Integrate the
    # learned velocity from t=1 toward zero instead of repeatedly applying a
    # full endpoint jump, which would over-correct and amplify texture noise.
    z=start
    for i in range(steps):
        t_value=(steps-i)/steps
        t=torch.full((b,),t_value,device=start.device)
        velocity=model(z,torch.zeros_like(t),t,condition)
        z=(z-velocity/steps).clamp(0,1)
    delta=z-condition['coarse']; protected=condition.get('protected')
    if protected is not None:
        delta=delta*(1-.92*protected)
    return (condition['coarse'] + residual_weight * delta).clamp(0,1)


def geometry_view_condition(condition):
    """Pose is supplied by rendered geometry/warps and query ray directions.

    Ground cameras never supervise a ten-metre camera origin. Remove the second
    absolute-pose FiLM path instead of extrapolating its arbitrary colour bias.
    The physical target camera used by the renderer/warp remains unchanged.
    """
    assert condition['context'].shape[-1]==302 and condition['spatial'].shape[1]==6
    result=dict(condition)
    result['context']=condition['context'].clone();result['context'][:,288:300]=0
    result['spatial']=condition['spatial'].clone();result['spatial'][:,3:]=0
    return result


def augment_warp_coverage(condition,generator):
    """Train on real missing RGB, including near-zero chase-like warp coverage."""
    result=dict(condition);mask=condition['mask'];b,_,_,h,w=mask.shape
    fractions=mask.new_tensor([0.,.05,.1,.25,.5,1.])
    probability=fractions[torch.randint(len(fractions),(b,),device=mask.device,generator=generator)]
    keep=torch.rand((b,1,1,(h+15)//16,(w+15)//16),device=mask.device,generator=generator)<probability[:,None,None,None,None]
    keep=F.interpolate(keep.float(),size=(1,h,w),mode='nearest')
    result['mask']=mask*keep
    # Do not leave the supposedly removed historical RGB available to the CNN.
    result['warp']=condition['warp']*keep
    return result


def endpoint_loss(model,condition,target,generator,kind=None):
    """Actual one-NFE inference endpoint is the primary supervised objective."""
    regularizer,values=meanflow_loss(model,condition,target,generator,kind)
    start=warm_start(condition,generator);b=len(start)
    estimate=start-model(start,start.new_zeros(b),start.new_ones(b),condition)
    error=(estimate-target).abs().mean(2);l1=error.mean();mse=(estimate-target).square().mean()
    edge=.5*(((estimate[...,1:]-estimate[...,:-1])-(target[...,1:]-target[...,:-1])).abs().mean()
             +((estimate[...,1:,:]-estimate[...,:-1,:])-(target[...,1:,:]-target[...,:-1,:])).abs().mean())
    temporal=((estimate[:,1:]-estimate[:,:-1])-(target[:,1:]-target[:,:-1])).abs().mean()
    loss=.1*regularizer+2*mse+.75*l1+.1*edge+.1*temporal
    values.update(endpoint_l1=float(l1.detach()),endpoint_mse=float(mse.detach()),endpoint_edge=float(edge.detach()),endpoint_temporal=float(temporal.detach()))
    if kind is not None:
        for cls,name,weight in ((1,'ground',1.),(2,'vehicle',3.),(3,'motorcycle',3.),(4,'pedestrian',3.)):
            if (kind==cls).any():
                term=error[kind==cls].mean();loss=loss+.25*weight*term;values['endpoint_'+name]=float(term.detach())
    return loss,values
