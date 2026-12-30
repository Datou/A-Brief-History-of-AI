"""Sensor-only scene assembly, without simulator metadata or teacher packages."""
import cv2
import numpy as np
import torch

from scene_packet import OUT, measurements, envelopes, find_poles, remove_fragments, patches
from scene_features import road_features, objects, SHAPES, BODY_SCALE, ROOF_SCALE, roof_base
from scene_train import SceneStudent
from geometry640_scene import local
from sensor_selfsup import measured_surface_points


def restore():
    ck=torch.load(OUT/'scene_student.pt',map_location='cpu',weights_only=True)
    model=SceneStudent()
    model.load_state_dict(ck['weights'])
    return model.cuda().eval(),ck


def decode(bodies,blocks,src,bpred,rpred):
    for b,p in zip(bodies,bpred):
        d=p[:13].clip(-2,2)*BODY_SCALE
        b['T'][:3,3]+=b['T'][:3,:2]@d[:2]
        b['size']=np.maximum(np.asarray(b['size'])+d[2:5],[1.,.45,.65])
        b['cabin']=np.clip(b['cabin']+d[5:7],[-.48,.06],[-.12,.42])
        b['color']=np.clip(b['color']+d[7:10],10,251)
        b['glass']=np.clip([20,30,39]+d[10:13],12,240)
        if not b.get('person'):
            b['shape']='bike' if b['bike'] else SHAPES[p[13:-1].argmax()]
        b['source_direction']=local(src,b['T'])
    roofs=[]
    for block,p in zip(blocks,rpred):
        if p[6]<0:
            continue
        x,far,lo,hi,eave,rise=roof_base(block)+p[:6].clip(-2,2)*ROOF_SCALE
        if hi-lo>2 and abs(far-x)>2:
            roofs.append(dict(x=x,far=far,lo=lo,hi=hi,eave=max(2.,eave),rise=max(.2,rise),
                              wall=block[3],top=block[4],sign=np.sign(far-x),shed=p[7]>0))
    return roofs


@torch.inference_mode()
def predict(model,name,t,detector=None):
    scans,poses,_=measurements(name,t,False,detector)
    blocks=envelopes(scans,poses)
    poles=find_poles(scans,poses)
    bodies,bx,rx=objects(scans,blocks)
    road=road_features(scans,poses)
    x=torch.from_numpy(road).cuda().permute(2,0,1)[None].float()/255
    b,r,rgb,line=model(torch.from_numpy(bx).cuda(),torch.from_numpy(rx).cuda(),x)
    roofs=decode(bodies,blocks,scans[-1].origin,b.cpu().numpy(),r.cpu().numpy())
    atlas=[patches(obj,scans) for obj in bodies]
    # Do not destructively remove static returns for a requested view.  A
    # visibility decision belongs to the renderer's depth buffer.  Mutating
    # scans here made tree crowns and other off-lane context disappear when a
    # later orbit angle was queried.
    observed_points, observed_colors, observed_support = measured_surface_points(scans, poses)
    return dict(scans=scans,poses=poses,bodies=bodies,roofs=roofs,blocks=blocks,poles=poles,
                atlas=atlas,road=(rgb[0].permute(1,2,0)*255).round().byte().cpu().numpy(),
                observed=road[:,:,3],lane=(line[0,0].sigmoid()*255).round().byte().cpu().numpy(),
                observed_points=observed_points, observed_colors=observed_colors,
                observed_support=observed_support)
