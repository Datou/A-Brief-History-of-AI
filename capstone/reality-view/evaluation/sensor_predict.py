"""Sensor-only inference for the fresh capture, independent of scene-v2 paths."""
import json
from pathlib import Path
import numpy as np
import torch

from scene_train import SceneStudent
from scene_packet import envelopes, find_poles, remove_fragments, patches
from scene_features import road_features, objects, SHAPES, BODY_SCALE, ROOF_SCALE, roof_base
from scene_predict import decode
from sensor_selfsup import measured_surface_points
from build_sensor_capture_cache import ROOT, measure


def restore(path=ROOT/'model-random'/'best.pt'):
    ck=torch.load(path,map_location='cpu',weights_only=False)
    model=SceneStudent().cuda().eval(); model.load_state_dict(ck['weights'])
    return model


@torch.inference_mode()
def predict(model,name,t,root=ROOT):
    scans,poses=measure(name,t,root/'cache'/name,root)
    blocks=envelopes(scans,poses); poles=find_poles(scans,poses)
    bodies,bx,rx=objects(scans,blocks); road=road_features(scans,poses)
    x=torch.from_numpy(road).cuda().permute(2,0,1)[None].float()/255.
    b,r,rgb,line=model(torch.from_numpy(bx).cuda(),torch.from_numpy(rx).cuda(),x)
    roofs=decode(bodies,blocks,scans[-1].origin,b.cpu().numpy(),r.cpu().numpy())
    atlas=[patches(obj,scans) for obj in bodies]
    # Static sensor returns are immutable scene state.  Occlusion is resolved
    # per output camera by the renderer, never by deleting scan fragments.
    p,c,s=measured_surface_points(scans,poses)
    return dict(scans=scans,poses=poses,bodies=bodies,roofs=roofs,blocks=blocks,poles=poles,atlas=atlas,
                road=(rgb[0].permute(1,2,0)*255).round().byte().cpu().numpy(),
                observed=road[:,:,3],lane=(line[0,0].sigmoid()*255).round().byte().cpu().numpy(),
                observed_points=p,observed_colors=c,observed_support=s)
