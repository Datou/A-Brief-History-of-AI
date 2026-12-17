"""Real four-frame target test, prefix-only conditioning, JVP, update and preview."""
import copy
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from causal_data import CausalClip,prepare,observation
from rgb_data import device
from rgb_causal_model import Reconstructor
from causal_video import Painter,conditions,meanflow_loss,sample
from chase import camera


def main():
    torch.set_num_threads(4);torch.manual_seed(91213)
    out=Path('D:/brilliant/out/check/causal-reality-20261211');out.mkdir(exist_ok=True)
    stream=CausalClip('E:/reality-data/rgb-reviewed-20261207/tr-10206-town')
    data,_=prepare(stream,44,0);data=device(data)
    scene=Reconstructor().cuda().eval();painter=Painter().cuda()
    started=time.monotonic();condition=conditions(scene,data,0)
    before={k:v.clone() for k,v in painter.state_dict().items()};scene_before={k:v.clone() for k,v in scene.state_dict().items()}
    target=[];kinds=[]
    for frame in range(45,49):
        observed=observation(stream,frame,0)
        target.append(F.interpolate(observed['rgb'].permute(2,0,1)[None].float()/255,(192,320),mode='bilinear',align_corners=False)[0])
        kinds.append(F.interpolate(observed['kind'][None,None].float(),(192,320),mode='nearest')[0,0].long())
    target=torch.stack(target)[None].cuda();kind=torch.stack(kinds)[None].cuda()
    # Conditions are tensor-only detached products of the prefix, not targets.
    assert all(not v.requires_grad for v in condition.values())
    repeated=conditions(scene,data,0)
    for key in condition:torch.testing.assert_close(condition[key],repeated[key],atol=2e-6,rtol=2e-6)
    optimizer=torch.optim.Adam(painter.parameters(),lr=1e-4);assert not optimizer.state
    loss,values=meanflow_loss(painter,condition,target,torch.Generator(device='cuda').manual_seed(1),kind)
    assert torch.isfinite(loss);loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(painter.parameters(),1.,error_if_nonfinite=True);optimizer.step()
    assert any(not torch.equal(v,before[k]) for k,v in painter.state_dict().items())
    assert all(torch.equal(v,scene_before[k]) for k,v in scene.state_dict().items())
    prediction=sample(painter,condition,seed=1)
    assert prediction.shape==target.shape and torch.isfinite(prediction).all()
    # Separate chase forecast preview; no dense GT exists for this target camera.
    c2e,K,_=camera();chase=conditions(scene,data,0,height=360,width=640,
        camera_override=(torch.tensor(c2e,device='cuda'),torch.tensor(K,device='cuda')))
    chase_prediction=sample(painter,chase,seed=1)[0].permute(0,2,3,1).cpu().numpy()
    images=[Image.fromarray((f*255).round().astype(np.uint8)) for f in chase_prediction]
    images[0].save(out/'untrained-painter-connection.gif',save_all=True,append_images=images[1:],duration=round(data['dt']*1000),loop=0)
    Image.fromarray((condition['mask'][0,0,0].cpu().numpy()*255).astype(np.uint8)).save(out/'warp-valid-mask.png')
    result=dict(passed=True,real_future_rgb_loss_targets=4,future_rgb_not_in_conditioning=True,
                previous_rgb='anchor-1 held-out camera; from source input',geometry_for_warp='predicted GS, not future depth',
                ego_and_actor_motion='current CAN / prefix velocity extrapolation, not actual future poses',
                meanflow_jvp_backward=True,actual_painter_update=True,geometry_unchanged_by_video_update=True,
                painter_parameters=sum(p.numel() for p in painter.parameters()),loss=values,gradient_norm=float(norm),
                warp_fraction=float(condition['mask'].mean()),peak_gpu_gb=torch.cuda.max_memory_allocated()/1e9,
                seconds=time.monotonic()-started,preview_warning='Only one check update; this GIF verifies plumbing, NOT trained quality or 36 FPS.')
    (out/'video-checks.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)


if __name__=='__main__':main()
