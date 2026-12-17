"""Fresh RGB+ANNA surface generator. LiDAR depth never masks RGB features.

Coarse sensor-derived tracks/ground seed queries; fixed building context remains
explicitly deferred. Separate position head permits isolated geometry experiments.
"""
import torch
from torch import nn
from torch.nn import functional as F

VERSION='rgb-primary-anna-v2'


class Reconstructor(nn.Module):
    def __init__(self,width=256,channels=96,actor_resolution=20):
        super().__init__();self.config=dict(width=width,channels=channels,actor_resolution=actor_resolution)
        def block(a,b):return nn.Sequential(nn.Conv2d(a,b,3,2,1),nn.SiLU(),nn.Conv2d(b,b,3,1,1),nn.SiLU())
        self.image1=block(3,32);self.image2=block(32,64);self.image3=block(64,128)
        self.fuse=nn.Conv2d(192,channels,1);self.visibility=nn.Conv2d(channels,1,1)
        self.query_embedding=nn.Embedding(6*actor_resolution**2+1,16)
        self.encoder=nn.Sequential(nn.Linear(channels*3+46,width),nn.SiLU(),
                                   nn.Linear(width,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU())
        self.position=nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Linear(width,3))
        self.geometry=nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Linear(width,8))
        self.appearance=nn.Sequential(nn.Linear(width,width//2),nn.SiLU(),nn.Linear(width//2,3))
        self.extent=nn.Sequential(nn.Linear(channels+5,width),nn.SiLU(),nn.Linear(width,3))
        for head in (self.position,self.geometry,self.appearance,self.extent):
            nn.init.zeros_(head[-1].weight);nn.init.zeros_(head[-1].bias)

    def position_means(self,data,hidden,radius,extent):
        group=data['query_group'];road=data['query_kind']==1
        means=data['anchors']+self.position(hidden).tanh()*radius
        return torch.where(road[:,None],means,means*extent[group])

    def forward(self,data):
        image=data['source_image'].permute(0,3,1,2).float()/255.;_,_,height,width=image.shape
        middle=self.image2(self.image1(image));deep=self.image3(middle)
        maps=self.fuse(torch.cat([middle,F.interpolate(deep,size=middle.shape[-2:],mode='bilinear',align_corners=False)],1))
        anchors,group=data['anchors'],data['query_group'];kind=data['query_kind'];T=data['source_transform'][:,group]
        world=(T[:,:,:3,:3]@anchors[None,:,:,None]).squeeze(-1)+T[:,:,:3,3]
        cam=torch.einsum('vij,vnj->vni',data['source_view'][:,:3,:3],world)+data['source_view'][:,None,:3,3]
        uv=cam@data['source_K'].T;uv=uv[:,:,:2]/cam[:,:,2:].clamp_min(1e-6)
        valid=(cam[:,:,2]>.3)&(uv[:,:,0]>=0)&(uv[:,:,0]<width)&(uv[:,:,1]>=0)&(uv[:,:,1]<height)&data['source_alive'][:,group]
        normal=(T[:,:,:3,:3]@data['normal'][None,:,:,None]).squeeze(-1)
        c2w=torch.linalg.inv(data['source_view']);direction=F.normalize(c2w[:,None,:3,3]-world,dim=-1)
        facing=(normal*direction).sum(-1)
        valid=valid&(facing>.03)
        # Source QUERY z-buffer, not measured LiDAR: no-return areas retain queries.
        with torch.no_grad():
            pixel=uv.long();pixel[:,:,0].clamp_(0,width-1);pixel[:,:,1].clamp_(0,height-1)
            ids=pixel[:,:,1]*width+pixel[:,:,0]
            depth=cam.new_full((len(image),height*width),float('inf'))
            depth.scatter_reduce_(1,ids,cam[:,:,2].masked_fill(~valid,float('inf')),reduce='amin')
            closest=depth.gather(1,ids)
            visible=(cam[:,:,2]<=closest+.12+.01*cam[:,:,2])&valid
            # Optional sensor-only visibility test. Preserve the legacy path by default.
            if 'road_occluded' in data:
                visible[:,kind==1] &= ~data['road_occluded']
        grid=(2*uv/uv.new_tensor([width,height])-1)[:,:,None,:]
        sampled=F.grid_sample(maps,grid,align_corners=False).squeeze(-1).permute(0,2,1)
        color=F.grid_sample(image,grid,align_corners=False).squeeze(-1).permute(0,2,1)
        confidence=F.grid_sample(self.visibility(maps),grid,align_corners=False).squeeze(1).squeeze(-1).sigmoid()
        weight=confidence*visible*facing.clamp(0,1).square();den=weight.sum(0).clamp_min(1e-6)
        fused=(sampled*weight[:,:,None]).sum(0)/den[:,None]
        variance=((sampled-fused[None]).square()*weight[:,:,None]).sum(0)/den[:,None]
        rgb=(color*weight[:,:,None]).sum(0)/den[:,None]
        rgb_variance=((color-rgb[None]).square()*weight[:,:,None]).sum(0)/den[:,None]
        observed=(weight.sum(0)>1e-4).float()
        count=torch.bincount(group,weights=observed,minlength=len(data['kind'])).clamp_min(1)[:,None]
        pooled=fused.new_zeros(len(data['kind']),fused.shape[-1]).index_add(0,group,fused*observed[:,None])/count
        pooled_rgb=rgb.new_zeros(len(data['kind']),3).index_add(0,group,rgb*observed[:,None])/count
        rgb=torch.where(observed[:,None]>0,rgb,pooled_rgb[group])
        position=anchors/data['dims'][group].clamp_min(.2)
        fourier=torch.cat([fn(position*f) for f in (3.14159265,6.2831853,12.5663706) for fn in (torch.sin,torch.cos)],-1)
        features=torch.cat([fused,pooled[group],(variance+1e-6).sqrt(),fourier,data['normal'],
                            F.one_hot(kind,5).float(),rgb,observed[:,None],self.query_embedding(data['query_code'])],-1)
        hidden=self.encoder(features);delta=self.geometry(hidden);appearance=self.appearance(hidden);road=kind==1
        radius=torch.where(road[:,None],data['base_scales']*2,data['dims'][group]*.3)
        radius=torch.stack([radius[:,0],radius[:,1],torch.where(road,radius.new_tensor(.3),radius[:,2])],-1)
        extent=self.extent(torch.cat([pooled,F.one_hot(data['kind'],5).float()],-1)).clamp(-1.4,1.4).exp()
        means=self.position_means(data,hidden,radius,extent)
        scales=(data['base_scales']*delta[:,:3].clamp(-3,2).exp()).clamp_min(.003)
        scales=torch.where(road[:,None],scales,scales*extent[group])
        quats=F.normalize(data['base_quats']+.7*delta[:,3:7].tanh(),dim=-1)
        opacity=torch.sigmoid(torch.where(road,delta[:,7]+.8,delta[:,7]-.5))
        colors=(rgb+.5*appearance.tanh()).clamp(0,1)
        n=len(data['context_xyz']);context_group=torch.zeros(n,device=group.device,dtype=torch.long)
        result=dict(means=torch.cat([data['context_xyz'],means]),
                    scales=torch.cat([data['context_spacing'][:,None].expand(-1,3).clamp(.01,.18),scales]),
                    quats=torch.cat([quats.new_tensor([1.,0.,0.,0.]).expand(n,4),quats]),
                    opacities=torch.cat([opacity.new_full((n,),.8),opacity]),colors=torch.cat([data['context_rgb'],colors]),
                    group=torch.cat([context_group,group]),prior=torch.cat([torch.zeros(n,device=group.device,dtype=torch.bool),observed<.5]))
        return result,dict(features=hidden,query_kind=kind,observed=observed,
                           reliable=(visible.sum(0)>=2)&(rgb_variance.mean(-1)<.15**2),
                           position_input=hidden.detach(),position_radius=radius.detach(),position_extent=extent.detach(),image_maps=maps)

    def candidate(self,data,base,aux):
        # Only position parameters have a graph; appearance/density/extent stay fixed.
        means=self.position_means(data,aux['position_input'],aux['position_radius'],aux['position_extent'])
        return dict(base,means=torch.cat([data['context_xyz'],means]))
