"""Fresh closed-loop evaluation of the refined display. Keep holdout2 reproducible."""
import argparse
from pathlib import Path
import aisle_run as engine
from aisle_contact import contact_view
from shared_data import digest,TRAIN,VAL,TEST
from shared_eval import dump

JOBS=[(549701,'left'),(549714,'right'),(549723,'full')]

def main(name):
    root=engine.BASE/name
    root.mkdir(exist_ok=False,parents=True)
    files=['aisle_release.py','aisle_contact.py','aisle_run.py','aisle_view.py','aisle_policy.py',
           'parking_memory.py','parking_view.py','parking_policy.py','aisle_sim.mjs','aisle_lot.js',
           'shared_model.py','drive_surface.py','shared_stream.py','loop_surface.py','loop_visibility.py',
           'shared_fast.py','geometry640_vehicles.py','geometry640_scene.py','stream_walls.py',
           'shared_live.py','loop_second.py','../unified/fsd_views.py','../../../_audit/jev/src/gpu-lidar.js',
           '../../../_audit/jev/src/simulation.js','../../../_audit/jev/src/planning.js']
    paths=[engine.HERE/f for f in files]+[engine.OUT/'rv.pt',engine.WEIGHT,
          engine.ROOT/'hero.bin',engine.ROOT/'geometry640_raster.dll']
    assert not set(seed for seed,_ in JOBS).intersection(TRAIN+VAL+TEST+(531101,537512,537519,537522,542624,542637,542641))
    signature=lambda:{str(p):digest(p) for p in paths}
    sig=signature()
    dump(root/'lock.json',dict(jobs=JOBS,signature=sig,display='contact'))
    old=engine.parking_view
    try:
        engine.parking_view=contact_view
        net=engine.decoder()
        for seed,task in JOBS:engine.run(root/task,seed,task,net)
    finally:
        engine.parking_view=old
    assert signature()==sig
    dump(root/'complete.json',dict(lock=digest(root/'lock.json'),
         runs={task:digest(root/task/'records.json') for _,task in JOBS}))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--name',default='holdout3')
    main(parser.parse_args().name)

