"""Bridge from one shared CUDA encoder packet to the portable vehicle tracker."""
import torch
from shared_model import lookup, G, N

@torch.inference_mode()
def packet(state):
    r=state['ranges']
    xyz=state['origin']+state['dirs']*r[...,None]
    rgb,ok=lookup(state['pano'],state['dirs'],state['focal'])
    sel=(r>1)&(xyz[...,2]>.23)&(xyz[...,2]<3.5)&(xyz[...,:2].abs().amax(2)<N*G/2)
    pts=xyz[sel]
    u=(pts[:,0]/G+N/2).long()
    v=(-pts[:,1]/G+N/2).long()
    sem=state['drive'][0,v,u]
    colors=torch.where(ok[...,None],rgb*255,-1.)
    return torch.cat([pts,colors[sel],sem[:,None]],1).cpu().numpy()

