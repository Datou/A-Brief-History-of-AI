"""Render causal GS and appearance priors separately, using real camera geometry."""
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from chase import camera
from model import render


def chase_view(data):
    c2e,K,spec=camera()
    pose=data['transform'][1]@torch.tensor(c2e,device=data['K'].device)
    episode=dict(data,K=torch.tensor(K,device=data['K'].device),width=640,height=360)
    return episode,dict(view=pose.inverse()),spec


@torch.no_grad()
def save_review(folder,model,data):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    g,aux=model(data);episode,view,spec=chase_view(data)
    prediction=render(g,episode,view)
    black=dict(g['background']);black.update(coefficients=torch.zeros_like(black['coefficients']),sky=torch.zeros_like(black['sky']),far=torch.zeros_like(black['far']))
    raw=render(dict(g,background=black),episode,view)
    near={k:(v[:aux['far_start']] if torch.is_tensor(v) else v) for k,v in g.items()}
    near_prediction=render(near,episode,view)
    for name,tensor in [('rgb',prediction[0]),('raw-geometry-rgb',raw[0]),('alpha',prediction[2]),
                        ('near-alpha',near_prediction[2]),('uncovered',prediction[2]<.01)]:
        array=tensor.float().cpu().numpy()
        Image.fromarray((array.clip(0,1)*255).round().astype(np.uint8)).save(folder/f'{name}.png')
    np.save(folder/'depth-m.npy',prediction[1].cpu().numpy())
    return dict(geometry_alpha=float(prediction[2].mean()),near_alpha=float(near_prediction[2].mean()),
                uncovered_fraction=float((prediction[2]<.01).float().mean()),far_gaussians=aux['far_count'],camera=spec)
