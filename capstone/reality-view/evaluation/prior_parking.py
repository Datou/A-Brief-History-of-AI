"""Supplementary low-speed views. The frozen three-angle benchmark is unchanged."""
import argparse
import json
import cv2
import numpy as np
import torch
import geometry640_sensors as sensors
from geometry640_scene import View, background, build_scans
from geometry640_vehicles import fit_bodies, shadows
from geometry640_profiles import refine, Sections
from geometry640_facades import envelopes
from geometry640_roofs import fit_roofs
from geometry640_texture import cameras, texture, patches
from geometry640_render import save
from geometry640_poles import find_poles, remove_fragments, draw_poles, visible_poles
from prior_split import BASE,TEST,FRAMES
from prior_features import predictor,vehicle_features,building_features
from prior_mesh import decode_car,loft,buildings

ROOT=BASE/'parking'


def camera(blend):
    # Follow an arc about ego. The ground footprint at full pitch is 28 x 15.75 m.
    t=np.clip(blend,0.,1.)
    u=t*t*(3-2*t)
    if u==0:
        return sensors.orbit_camera(0)
    theta=np.arctan2(5.53,17.74)*(1-u)+np.pi/2*u
    radius=np.hypot(17.74,5.53)*(1-u)+21*u
    return sensors.orbit_camera(0,radius*np.cos(theta),radius*np.sin(theta),
                                10+80*u,482-2*u)


class LowSpeedView:
    """Optional CAN speed heuristic. Does not infer parking intent."""
    def __init__(self):
        self.active=False
        self.slow=0.
        self.blend=0.

    def step(self,speed,dt):
        if dt<0 or not np.isfinite([speed,dt]).all():
            raise ValueError('Invalid CAN sample')
        self.slow=self.slow+dt if abs(speed)<1.2 else 0.
        if self.slow>=.6:
            self.active=True
        if abs(speed)>2.2:
            self.active=False
        self.blend=float(np.clip(self.blend+(dt/.9)*(1 if self.active else -1),0.,1.))
        return self.blend


def reconstruct(name,t,car,roof):
    sensors.LOGS=BASE/'logs'
    stream=sensors.make_stream(name,t,BASE/'cache')
    seq=stream.index['frames'][:t+1]
    mode=LowSpeedView()
    for last,now in zip(seq,seq[1:]):
        mode.step(now['can']['speed'],now['t']-last['t'])
    assert mode.blend==1
    scans,poses=build_scans(stream,name,t,BASE/'cache',True)
    cameras(scans,stream)
    vehicles={b['id']:decode_car(b,car(x)) for b,x in vehicle_features(scans[-1],fit_bodies(scans))}
    bodies=[vehicles.get(b['id'],b) for b in refine(scans)]
    atlas=[patches(b,scans) for b in bodies]
    blocks=envelopes(scans,poses)
    roofs=fit_roofs(scans,poses,blocks)
    outputs={i:roof(x) for i,x in building_features(scans[-1],blocks)}
    view=View(sensors.WORK,0,camera=camera(mode.blend))
    poles=visible_poles(view,find_poles(scans,poses))
    remove_fragments(scans,poses,poles)
    background(view,scans,poses)
    buildings(view,blocks,outputs,roofs)
    draw_poles(view,poles)
    shadows(view,bodies)
    for i,b in enumerate(bodies):
        if b['shape']=='learned':
            loft(view,b,i+16)
        else:
            Sections().insert(view,b,i+16)
    view.owner[np.isin(view.owner,[10,11])]=8
    texture(view,scans,poses,bodies,atlas)
    folder=ROOT/name/str(t)
    folder.mkdir(parents=True,exist_ok=True)
    save(view,folder,'learned')
    print(name,t,seq[-1]['can']['speed'],mode.blend,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--replay',action='store_true')
    ap.add_argument('--port',type=int,default=5189)
    args=ap.parse_args()
    if args.replay:
        from prior_reference import replay
        assert all((ROOT/n/str(t)/'learned.png').exists() for n in TEST for t in FRAMES)
        rows=[r for n in TEST for r in replay(n,'top',args.port,camera=camera(1),output=ROOT/'reference')]
        (ROOT/'visibility.json').write_text(json.dumps(rows,indent=2))
    else:
        torch.set_num_threads(1)
        cv2.setNumThreads(2)
        car,roof=predictor('car'),predictor('roof')
        for name in TEST:
            for t in FRAMES:
                reconstruct(name,t,car,roof)
