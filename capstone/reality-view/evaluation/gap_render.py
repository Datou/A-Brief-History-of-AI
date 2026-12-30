"""Frozen vehicle branch, plus sensor evidence cached for independent completion."""
import argparse
import json
import time
import numpy as np
import torch
import cv2
import geometry640_sensors as sensors
from geometry640_scene import View, Scan, build_scans, background
from geometry640_vehicles import fit_bodies,shadows
from geometry640_facades import envelopes
from geometry640_roofs import fit_roofs,complete
from geometry640_profiles import refine,Sections
from geometry640_texture import texture,patches,cameras
from geometry640_poles import find_poles,remove_fragments,draw_poles,visible_poles
from geometry640_render import save,serialize
from prior_features import predictor,vehicle_features
from prior_mesh import loft,decode_car
from prior_split import TEST,FRAMES,YAWS
from gap_planes import from_scan
from gap_audit import ROOT,DEV,NAMES


def run(name,t,model):
    dev=name in TEST
    root=DEV if dev else ROOT
    sensors.LOGS=root/'logs'
    cache=root/'cache'
    deadline=time.time()+900
    while not (cache/name/f'det-{t}.json').exists():
        if time.time()>deadline:
            raise TimeoutError(name)
        time.sleep(3)
    stream=sensors.make_stream(name,t,cache)
    if dev:
        now=Scan(stream,name,t,cache,True)
    else:
        scans,poses=build_scans(stream,name,t,cache,False)
        now=scans[-1]
        assert max(s.t for s in scans)==now.t==t
    planes=from_scan(now)
    fp=ROOT/'planes'/f'{name}-{t}.json'
    fp.parent.mkdir(parents=True,exist_ok=True)
    fp.write_text(json.dumps(planes,default=serialize))
    print(name,t,len(planes),flush=True)
    if dev:
        return
    cameras(scans,stream)
    predicted={b['id']:decode_car(b,model(x)) for b,x in vehicle_features(now,fit_bodies(scans))}
    bodies=[predicted.get(b['id'],b) for b in refine(scans)]
    atlases=[patches(b,scans) for b in bodies]
    blocks=envelopes(scans,poses)
    roofs=fit_roofs(scans,poses,blocks)
    poles=find_poles(scans,poses)
    surfaces=[s.surface.copy() for s in scans]
    for yaw in YAWS:
        folder=ROOT/'results'/f'{name}-f{t}-yaw{yaw}'
        folder.mkdir(parents=True,exist_ok=True)
        view=View(sensors.WORK,yaw)
        visible=visible_poles(view,poles)
        for s,mask in zip(scans,surfaces):
            s.surface=mask.copy()
        remove_fragments(scans,poses,visible)
        interiors=[b for b in blocks if np.all(view.origin[:2]>b[0])
                   and np.all(view.origin[:2]<b[1]) and view.origin[2]<b[2]]
        background(view,scans,poses,interiors)
        complete(view,blocks,roofs)
        draw_poles(view,visible)
        shadows(view,bodies)
        for i,b in enumerate(bodies):
            if b['shape']=='learned':
                loft(view,b,i+16)
            else:
                Sections().insert(view,b,i+16)
        texture(view,scans,poses,bodies,atlases)
        save(view,folder,'vehicle')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--dev',action='store_true')
    args=ap.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    model=predictor('car')
    for n in TEST if args.dev else NAMES:
        for t in FRAMES:
            run(n,t,model)
