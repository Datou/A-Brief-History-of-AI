"""Parking maneuvers in the simulator. Measurements become available only after the run."""
import argparse,json,subprocess,time
from pathlib import Path
import torch,numpy as np,cv2
from loop_second import exchange
from shared_model import Clip,HERE,OUT,WEIGHT
from shared_live import decoder
from shared_eval import dump,save,digest
from shared_stream import StreamEncoder
from aisle_policy import Aisle
from aisle_view import parking_view
from aisle_view import auto_camera
from drive_surface import ROOT

BASE=OUT/'aisle'
JOBS=[(542624,'left'),(542637,'right'),(542641,'full')]

@torch.inference_mode()
def run(d,seed,task,net):
    d.mkdir(parents=True,exist_ok=False)
    policy=Aisle()
    enc=StreamEncoder()
    records=[]
    with subprocess.Popen(['node',str(HERE/'aisle_sim.mjs'),str(d),str(seed),'city',task],
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='utf8') as proc:
        meta=json.loads(proc.stdout.readline())
        frames=[]
        meta.update(seed=seed,type='city',frames=frames)
        controls=None
        try:
            for t in range(110):
                f=exchange(proc,controls=controls)
                if f.get('crash'):break
                frames.append(f)
                controls=dict(steer=0,throttle=0,brake=.7)
                if t<4:continue
                if t==4:
                    dump(d/'index.json',meta)
                    (d/'ranges.bin').write_bytes(b''.join((d/f'{j}.bin').read_bytes() for j in range(5)))
                    clip=Clip(d)
                    clip.idx=meta
                    scans=list(clip.ranges.copy())
                    clip.ranges=scans
                else:scans.append(np.fromfile(d/f'{t}.bin',np.uint16).reshape(128,1024))
                clip.n=len(frames)
                torch.cuda.synchronize()
                start=time.perf_counter()
                state=enc.encode(clip,t,'day')
                drive=state['drive'].clone()
                phase,controls,path=policy.step(state,f)
                torch.cuda.synchronize()
                split=time.perf_counter()
                camera=auto_camera(policy,t)
                raw,hud=parking_view(state,net,camera,policy,path)
                torch.cuda.synchronize()
                end=time.perf_counter()
                assert torch.equal(state['drive'],drive)
                assert all(np.isfinite(list(controls.values())))
                stem=f'{t:03d}'
                hashes={k:save(d/f'{stem}-{k}.png',pic)[1] for k,pic in [('rv',raw),('hud',hud)]}
                r=dict(t=t,phase=phase,can=f['can'],controls=controls,files=hashes,detected=policy.bay,
                     angle=float(np.degrees(np.arcsin(np.clip(-camera[0][2,2],-1,1)))),
                     encode_drive_ms=1000*(split-start),rv_ms=1000*(end-split),ms=1000*(end-start))
                records.append(r)
                final=policy.settled>=3 or (phase=='no_clear_bay' and abs(f['can']['speed'])<.01) or (t>=20 and phase=='obstacle' and abs(f['can']['speed'])<.01) or t==109
                if final or t in [4,8,12,20,30,40,50,60,70,80,90,100]:
                    dump(d/f'{stem}-prediction.json',r)
                    P,K,_=camera
                    exchange(proc,pose=P.tolist(),f=float(K[0,0]),stem=stem)
                    print(seed,t,phase,round(f['can']['speed'],2),round(policy.x,2),round(policy.y,2),round(np.degrees(policy.theta),2),flush=True)
                if final:break
            exchange(proc,end=True)
        finally:proc.stdin.close()
    dump(d/'index.json',meta)
    (d/'ranges.bin').write_bytes(b''.join((d/f'{j}.bin').read_bytes() for j in range(len(frames))))
    dump(d/'records.json',records)
    audit=json.loads((d/'audit.json').read_text())
    score=audit['parking']
    for r in records:
        if r['t']+1<len(audit['audit']):assert r['controls']==audit['audit'][r['t']+1]['cmd']
    score.update(crash=audit['crash'],last=records[-1]['phase'],applied=len(audit['audit'])-5)
    if task=='full':
        passed=score['travel']>5 and all(r['detected'] is None and r['can']['speed']>=0 for r in records) and score['last']=='no_clear_bay'
    elif score['blocked']:
        passed=score['travel']<.02 and score['last'] in ('no_clear_bay','obstacle')
    else:
        passed=all(k in [r['phase'] for r in records] for k in ['search','stage','shift','turn','insert']) and score['clearance']>0 and abs(score['angle'])<5 and abs(score['lateral'])<.30 and abs(score['along'])<.4 and score['last']=='parked'
    score['passed']=passed and score['stopped'] and not score['crash']
    score['ms']={k:np.percentile([r[k] for r in records[2:]],[50,95]).tolist() for k in ('encode_drive_ms','rv_ms','ms')}
    dump(d/'result.json',score)
    print(task,score,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--name',default='holdout2')
    p.add_argument('--dev',action='store_true')
    args=p.parse_args()
    jobs=[(531101,'right')] if args.dev else JOBS
    folder=BASE/args.name
    folder.mkdir(exist_ok=False,parents=True)
    paths=[HERE/k for k in ('aisle_run.py','aisle_view.py','aisle_policy.py','parking_memory.py','parking_view.py','parking_policy.py','aisle_sim.mjs','aisle_lot.js',
        'shared_model.py','drive_surface.py','shared_stream.py','loop_surface.py','loop_visibility.py')]
    paths+=[OUT/'rv.pt',WEIGHT,ROOT/'hero.bin',ROOT/'geometry640_raster.dll']
    paths.extend(HERE/k for k in ('shared_fast.py','geometry640_vehicles.py','geometry640_scene.py',
       'stream_walls.py','../../../_audit/jev/src/gpu-lidar.js','../../../_audit/jev/src/simulation.js'))
    sig={str(p):digest(p) for p in paths}
    dump(folder/'lock.json',dict(jobs=jobs,signature=sig))
    net=decoder()
    for seed,task in jobs:run(folder/task,seed,task,net)
    assert sig=={str(p):digest(p) for p in paths}
    dump(folder/'complete.json',dict(lock=digest(folder/'lock.json'),
         runs={task:digest(folder/task/'records.json') for _,task in jobs}))



