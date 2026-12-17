"""RGB scene v3: causal inputs, extended road, learnable far GS and sky/far RGB.

Directional backgrounds are appearance priors, NEVER counted as geometry alpha.
All modules start randomly; the near-field decoder retains lane/actor priority.
"""
import torch
from torch import nn
from torch.nn import functional as F
from rgb_primary_model import Reconstructor as NearReconstructor

VERSION='causal-rgb-anna-far-sky-v3'


class Reconstructor(NearReconstructor):
    def __init__(self,width=256,channels=96,actor_resolution=20):
        super().__init__(width,channels,actor_resolution)
        self.far_head=nn.Sequential(nn.Conv2d(channels,64,1),nn.SiLU(),nn.Conv2d(64,6,1))
        self.background_head=nn.Sequential(nn.Linear(channels*3,128),nn.SiLU(),nn.Linear(128,54))
        for head in [self.far_head,self.background_head]:
            nn.init.zeros_(head[-1].weight);nn.init.zeros_(head[-1].bias)

    def forward(self,data):
        g,aux=super().forward(data);maps=aux['image_maps'];image=data['source_image'].permute(0,3,1,2).float()/255
        selected=[]
        for cam in range(6):
            indices=(data['source_cameras']==cam).nonzero()[:,0]
            assert len(indices),'History must retain each camera, including the held-out current view'
            selected.append(indices[data['source_frames'][indices].argmax()])
        selected=torch.stack(selected);features=F.adaptive_avg_pool2d(maps[selected],(16,28))
        rgb=F.interpolate(image[selected],(16,28),mode='bilinear',align_corners=False).permute(0,2,3,1)
        delta=self.far_head(features).permute(0,2,3,1)
        height,width=image.shape[-2:];K=data['source_K']
        y,x=torch.meshgrid((torch.arange(16,device=image.device)+.5)*height/16,
                           (torch.arange(28,device=image.device)+.5)*width/28,indexing='ij')
        ray=torch.stack([(x-K[0,2])/K[0,0],(y-K[1,2])/K[1,1],torch.ones_like(x)],-1)
        camera=torch.linalg.inv(data['source_view'][selected]);directions=F.normalize(torch.einsum('vij,hwj->vhwi',camera[:,:3,:3],ray),dim=-1)
        distance=60+90*delta[...,0].sigmoid()
        means=camera[:,None,None,:3,3]+directions*distance[...,None]
        footprint=distance*(width/28/K[0,0])*.55
        scales=(footprint*delta[...,1].clamp(-1,1).exp()).clamp(.2,6.)
        # Upper/near-horizon support is for far streetscape, not near road surfaces.
        keep=directions[...,2]>-.03
        contrast=(rgb-data['sky_rgb']).abs().mean(-1).div(.15).clamp(0,1)
        opacity=.12*(delta[...,2]-2).sigmoid()*contrast
        colors=(rgb+.25*delta[...,3:].tanh()).clamp(0,1)
        n=int(keep.sum());start=len(g['means'])
        for key,value in dict(means=means[keep],scales=scales[keep][:,None].expand(-1,3),
                              quats=image.new_tensor([1.,0.,0.,0.]).expand(n,4),opacities=opacity[keep],
                              colors=colors[keep],group=torch.zeros(n,device=image.device,dtype=torch.long),
                              prior=torch.ones(n,device=image.device,dtype=torch.bool)).items():
            g[key]=torch.cat([g[key],value])
        # Directional coefficients retain camera azimuth information through moments.
        pooled=maps.mean((-2,-1));forward=camera[:,:3,2]@data['transform'][1,:3,:3]
        pooled=pooled[selected]
        moments=torch.cat([pooled.mean(0),(pooled*forward[:,0,None]).mean(0),(pooled*forward[:,1,None]).mean(0)])
        background_features=moments.detach()+.2*(moments-moments.detach())
        coefficients=self.background_head(background_features).reshape(2,9,3)
        road_color=g['colors'][len(data['context_xyz']):start][data['query_kind']==1].mean(0).detach()
        g['background']=dict(coefficients=coefficients,sky=data['sky_rgb'],far=road_color,
                             world_to_ego=data['transform'][1,:3,:3])
        aux.update(far_start=start,far_count=n,global_feature=moments)
        return g,aux

    def candidate(self,data,base,aux):
        # Retain far GS unchanged; geometry auxiliary can update near positions only.
        means=self.position_means(data,aux['position_input'],aux['position_radius'],aux['position_extent'])
        return dict(base,means=torch.cat([data['context_xyz'],means,base['means'][aux['far_start']:].detach()]))


def background_color(background,rays_world):
    direction=F.normalize(rays_world,dim=-1)@background['world_to_ego']
    x,y,z=direction.unbind(-1)
    basis=torch.stack([torch.ones_like(x),x,y,z,x*y,x*z,y*z,x*x-y*y,3*z*z-1],-1)
    coefficients=background['coefficients'];sky=background['sky']+.25*(basis@coefficients[0]).tanh()
    far=background['far']+.25*(basis@coefficients[1]).tanh()
    return torch.where((rays_world[...,2]>0)[...,None],sky,far).clamp(0,1)
