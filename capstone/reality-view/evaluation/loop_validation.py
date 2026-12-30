"""Frozen validation for visibility-aware completion; reuse the same feedback protocol."""
import argparse
import loop_second as engine
from loop_visibility import VisibleLayer
from shared_data import TRAIN,TEST,VAL,digest
from shared_eval import dump
from shared_model import HERE,WEIGHT,OUT
from drive_surface import ROOT

JOBS=[(498821,'town','stop'),(498822,'city','restart'),(498823,'town','yield')]

def main(name):
    engine.YAWS=(-26,6,23)
    engine.STAMPS=(11,19,25,36,43)
    forbidden=set(TRAIN+TEST+VAL+(491101,493601,493602,493603,495711,495712,495713,482319,482321))
    assert not forbidden.intersection(j[0] for j in JOBS)
    root=engine.BASE/name
    root.mkdir(parents=True,exist_ok=False)
    paths=[HERE/k for k in ('loop_validation.py','loop_second.py','loop_traffic.mjs','loop_policy.mjs',
        'loop_visibility.py','loop_surface.py','drive_surface.py','shared_stream.py','shared_model.py',
        'shared_fast.py','stream_walls.py','geometry640_vehicles.py','geometry640_scene.py',
        '../../../_audit/jev/src/gpu-lidar.js','../../drive-harness/src/policy-bev-baseline.js',
        '../../drive-harness/src/controller.js','../../drive-harness/src/action.js')]
    paths.extend((WEIGHT,OUT/'rv.pt',ROOT/'hero.bin',ROOT/'geometry640_raster.dll'))
    signature=lambda:{str(p):digest(p) for p in paths}
    lock=dict(signature=signature(),jobs=JOBS,steps=56,yaws=engine.YAWS,stamps=engine.STAMPS)
    dump(root/'lock.json',lock)
    enc,net=engine.StreamEncoder(),engine.decoder()
    for job in JOBS:engine.episode(job,root/job[2],lock['steps'],enc,net,VisibleLayer)
    assert signature()==lock['signature']
    dump(root/'complete.json',dict(lock=digest(root/'lock.json'),
        results={task:digest(root/task/'actions.json') for _,_,task in JOBS}))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--name',default='holdout3')
    main(parser.parse_args().name)
