"""RGB-led continuous surface generation, geometric measurements as constraints.

No measured actor/road points are emitted as output Gaussians. Full source images
have a CNN path; calibrated surface queries fuse pixels even without LiDAR hits.
Only known foreground returns downweight occluded RGB samples. Fixed background
context is explicitly retained from the prior sensor pipeline for this stage.
"""
import torch
from torch import nn
from torch.nn import functional as F

VERSION='rgb-surface-anna-v1'


class Reconstructor(nn.Module):
    def __init__(self,width=128,channels=64):
        super().__init__();self.config=dict(width=width,channels=channels)
        def block(a,b):return nn.Sequential(nn.Conv2d(a,b,3,2,1),nn.SiLU(),nn.Conv2d(b,b,3,1,1),nn.SiLU())
        self.image1=block(3,24);self.image2=block(24,48);self.image3=block(48,64)
        self.fuse=nn.Conv2d(112,channels,1);self.visibility=nn.Conv2d(channels,1,1)
        self.query_embedding=nn.Embedding(865,16)
        self.encoder=nn.Sequential(nn.Linear(channels*2+46,width),nn.SiLU(),
                                   nn.Linear(width,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU())
        self.geometry=nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Linear(width,11))
        self.appearance=nn.Sequential(nn.Linear(width,width//2),nn.SiLU(),nn.Linear(width//2,3))
        self.extent=nn.Sequential(nn.Linear(channels+5,width),nn.SiLU(),nn.Linear(width,3))
        for head in (self.geometry,self.appearance,self.extent):
            nn.init.zeros_(head[-1].weight);nn.init.zeros_(head[-1].bias)

    def forward(self,data):
        image=data['source_image'].permute(0,3,1,2).float()/255.
        middle=self.image2(self.image1(image));deep=self.image3(middle)
        maps=self.fuse(torch.cat([middle,F.interpolate(deep,size=middle.shape[-2:],mode='bilinear',align_corners=False)],1))
        anchors,group=data['anchors'],data['query_group'];kind=data['query_kind']
        # Coarse query positions, not measured points, determine where to read RGB.
        T=data['source_transform'][:,group]
        world=(T[:,:,:3,:3]@anchors[None,:,:,None]).squeeze(-1)+T[:,:,:3,3]
        view=data['source_view'];cam=torch.einsum('vij,vnj->vni',view[:,:3,:3],world)+view[:,None,:3,3]
        uv=cam@data['source_K'].T;uv=uv[:,:,:2]/cam[:,:,2:].clamp_min(1e-6)
        valid=(cam[:,:,2]>.3)&(uv[:,:,0]>=0)&(uv[:,:,0]<320)&(uv[:,:,1]>=0)&(uv[:,:,1]<192)&data['source_alive'][:,group]
        grid=(2*uv/uv.new_tensor([320.,192.])-1)[:,:,None,:]
        sampled=F.grid_sample(maps,grid,align_corners=False).squeeze(-1).permute(0,2,1)
        color=F.grid_sample(image,grid,align_corners=False).squeeze(-1).permute(0,2,1)
        confidence=F.grid_sample(self.visibility(maps),grid,align_corners=False).squeeze(1).squeeze(-1).sigmoid()
        known=data['source_depth'].isfinite()
        measured=F.grid_sample(torch.where(known,data['source_depth'],10000.)[:,None],grid,mode='nearest',align_corners=False).squeeze(1).squeeze(-1)
        supported=F.grid_sample(known.float()[:,None],grid,mode='nearest',align_corners=False).squeeze(1).squeeze(-1)>.5
        # No return means unknown, never invalid/empty. Only known nearer evidence
        # can downweight a source pixel behind another surface.
        occlusion=torch.where(supported,((measured-cam[:,:,2]+.4)/.2).sigmoid(),torch.ones_like(measured))
        weight=confidence*valid*occlusion;den=weight.sum(0).clamp_min(1e-6)
        fused=(sampled*weight[:,:,None]).sum(0)/den[:,None]
        rgb=(color*weight[:,:,None]).sum(0)/den[:,None]
        observed=(weight.sum(0)>1e-4).float()
        count=torch.bincount(group,weights=observed,minlength=len(data['kind'])).clamp_min(1)[:,None]
        pooled=fused.new_zeros(len(data['kind']),fused.shape[-1]).index_add(0,group,fused*observed[:,None])/count
        pooled_rgb=rgb.new_zeros(len(data['kind']),3).index_add(0,group,rgb*observed[:,None])/count
        rgb=torch.where(observed[:,None]>0,rgb,pooled_rgb[group])
        position=anchors/data['dims'][group].clamp_min(.2)
        fourier=torch.cat([fn(position*f) for f in (3.14159265,6.2831853,12.5663706) for fn in (torch.sin,torch.cos)],-1)
        features=torch.cat([fused,pooled[group],fourier,data['normal'],F.one_hot(kind,5).float(),rgb,
                            observed[:,None],self.query_embedding(data['query_code'])],-1)
        hidden=self.encoder(features);delta=self.geometry(hidden);appearance=self.appearance(hidden)
        road=kind==1
        radius=torch.where(road[:,None],data['base_scales']*2,data['dims'][group]*.3)
        radius=torch.stack([radius[:,0],radius[:,1],torch.where(road,radius.new_tensor(.3),radius[:,2])],-1)
        means=anchors+delta[:,:3].tanh()*radius
        scales=(data['base_scales']*delta[:,3:6].clamp(-3,2).exp()).clamp_min(.003)
        # Visible LiDAR extents are only a seed: RGB can change full body dimensions.
        extent=self.extent(torch.cat([pooled,F.one_hot(data['kind'],5).float()],-1)).clamp(-1.4,1.4).exp()
        means=torch.where(road[:,None],means,means*extent[group])
        scales=torch.where(road[:,None],scales,scales*extent[group])
        quats=F.normalize(data['base_quats']+.7*delta[:,6:10].tanh(),dim=-1)
        opacity=torch.sigmoid(torch.where(road,delta[:,10]+.8,delta[:,10]-.5))
        colors=(rgb+.5*appearance.tanh()).clamp(0,1)
        # Background is a fixed, clearly separated context, not the road/actor generator.
        n=len(data['context_xyz']);context_group=torch.zeros(n,device=group.device,dtype=torch.long)
        result=dict(means=torch.cat([data['context_xyz'],means]),
                    scales=torch.cat([data['context_spacing'][:,None].expand(-1,3).clamp(.01,.18),scales]),
                    quats=torch.cat([quats.new_tensor([1.,0.,0.,0.]).expand(n,4),quats]),
                    opacities=torch.cat([opacity.new_full((n,),.8),opacity]),colors=torch.cat([data['context_rgb'],colors]),
                    group=torch.cat([context_group,group]),prior=torch.cat([torch.zeros(n,device=group.device,dtype=torch.bool),observed<.5]))
        return result,dict(features=hidden,query_kind=kind,observed=observed)
