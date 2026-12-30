"""Gate vehicle templates by visibility of the real samples in a requested view."""
import torch
import numpy as np
from loop_surface import VehicleLayer
from geometry640_scene import View
from drive_surface import ROOT
from shared_fast import gpu

class VisibleLayer(VehicleLayer):
    def __init__(self,s):
        super().__init__(s)
        self.source=s['origin'].cpu().numpy()
    def draw(self,layers,yaw):
        if not self.bodies:return layers
        image,cover,depth,xy=layers
        view=View(ROOT,yaw)
        trust=[0.]
        for idx,(xyz,color,end) in enumerate(self.bodies,1):
            center=np.array(self.summary[idx-1]['xy'])
            a=self.source[:2]-center
            b=view.origin[:2]-center
            cos=np.dot(a,b)/max(.01,np.linalg.norm(a)*np.linalg.norm(b))
            # A nearly coincident viewpoint already sees the measured face.
            # Greater parallax reveals missing parts of the vehicle.
            trust.append(float(np.clip((.94-cos)*1.1,0,1))*(.35 if end else 1))
            view.mesh(xyz,color,idx)
        z=gpu(view.z)
        mesh=gpu(view.owner)>0
        confidence=gpu(np.array(trust,np.float32))[gpu(view.owner).long()]
        # Do not paint over measured vehicle textures to replace them with
        # the template. Only bridge to farther faces at large view differences.
        fill=mesh&(~cover|(depth>z+1.35))&(confidence>0)
        support=torch.nn.functional.avg_pool2d(mesh.float()[None],7,1,3)[0]
        weight=confidence*support.square()*fill
        out=torch.lerp(image.float(),gpu(view.image).float(),weight[...,None]).round().byte()
        return out,cover|fill,torch.where(fill,z,depth),xy


