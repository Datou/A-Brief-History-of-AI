"""Run paired reconstructions with only recorded inputs and trained weights."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
import torch
import geometry640_sensors as sensors
from geometry640_scene import View, background, build_scans
from geometry640_vehicles import fit_bodies, shadows
from geometry640_profiles import refine, Sections
from geometry640_facades import envelopes
from geometry640_roofs import fit_roofs, complete
from geometry640_texture import cameras, texture, patches
from geometry640_render import save,serialize
from geometry640_poles import find_poles, remove_fragments, draw_poles, visible_poles
from prior_split import BASE,TEST,FRAMES,YAWS
from prior_features import predictor,vehicle_features,building_features
from prior_mesh import decode_car,loft,buildings

VARIANTS=('rules','vehicle','roof','learned')


def result(name,t,yaw):
    return BASE/'results'/f'{name}-f{t}-yaw{yaw}'


def run(name,t,car,roof):
    sensors.LOGS=BASE/'logs'
    stream=sensors.make_stream(name,t,BASE/'cache')
    scans,poses=build_scans(stream,name,t,BASE/'cache',True)
    assert max(s.t for s in scans)==scans[-1].t==t
    cameras(scans,stream)
    original=refine(scans)
    vehicles={b['id']:decode_car(b,car(x)) for b,x in vehicle_features(scans[-1],fit_bodies(scans))}
    adjusted=[vehicles.get(b['id'],b) for b in original]
    choices=[(bs,[patches(b,scans) for b in bs]) for bs in (original,adjusted)]
    blocks=envelopes(scans,poses)
    roofs=fit_roofs(scans,poses,blocks)
    outputs={i:roof(x) for i,x in building_features(scans[-1],blocks)}
    poles=find_poles(scans,poses)
    surfaces=[s.surface.copy() for s in scans]
    for yaw in YAWS:
        folder=result(name,t,yaw)
        folder.mkdir(parents=True,exist_ok=True)
        view=View(sensors.WORK,yaw)
        visible=visible_poles(view,poles)
        for s,mask in zip(scans,surfaces):
            s.surface=mask.copy()
        remove_fragments(scans,poses,visible)
        interiors=[b for b in blocks if np.all(view.origin[:2]>b[0])
                   and np.all(view.origin[:2]<b[1]) and view.origin[2]<b[2]]
        background(view,scans,poses,interiors)
        raw=view.image.copy(),view.z.copy(),view.owner.copy()
        for j,label in enumerate(VARIANTS):
            view.image,view.z,view.owner=(v.copy() for v in raw)
            if j>=2:
                buildings(view,blocks,outputs,roofs)
            else:
                complete(view,blocks,roofs)
            draw_poles(view,visible)
            bodies,atlas=choices[j%2]
            shadows(view,bodies)
            learned_ids=[]
            for i,b in enumerate(bodies):
                if b['shape']=='learned':
                    loft(view,b,i+16)
                    learned_ids.append(i+16)
                else:
                    Sections().insert(view,b,i+16)
            if label=='learned':
                pixels=[int(m.sum()) for m in (np.isin(view.owner,learned_ids),view.owner==10,view.owner==11)]
            view.owner[np.isin(view.owner,[10,11])]=8
            texture(view,scans,poses,bodies,atlas)
            save(view,folder,label)
        info=dict(clip=name,t=t,yaw=yaw,frames=[s.t for s in scans],pixels=pixels,
                  cars=len(vehicles),total=sum(not b['bike'] for b in original),
                  learned_blocks=len(outputs),blocks=len(blocks),bodies=adjusted,
                  grids=outputs,footprints=blocks)
        (folder/'geometry.json').write_text(json.dumps(info,default=serialize))
        print(name,t,yaw,len(vehicles),len(outputs),pixels,flush=True)


def seal():
    files=[BASE/(k+'.pt') for k in ['car','roof']]
    files+=[Path(__file__).with_name(f'prior_{n}.py') for n in ('split','features','mesh','infer','prepare','train')]
    for name in TEST:
        for t in FRAMES:
            for yaw in YAWS:
                folder=result(name,t,yaw)
                files.append(folder/'geometry.json')
                for k in VARIANTS:
                    png=folder/(k+'.png')
                    assert cv2.imread(str(png)).shape==(360,640,3)
                    files.extend([png,png.with_suffix('.npz')])
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    with (BASE/'predictions.json').open('x') as f:
        json.dump(hashes,f,indent=2)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--seal',action='store_true')
    ap.add_argument('--clips',nargs='+',choices=TEST,default=TEST)
    args=ap.parse_args()
    if args.seal:
        seal()
    else:
        assert not (BASE/'predictions.json').exists()
        cv2.setNumThreads(2)
        torch.set_num_threads(1)
        car,roof=predictor('car'),predictor('roof')
        for name in args.clips:
            for t in FRAMES:
                run(name,t,car,roof)
