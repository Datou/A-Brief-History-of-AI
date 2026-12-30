"""Synchronous 5 Hz simulation. Commands are held across four physics substeps."""
import argparse,subprocess,json,time
from pathlib import Path
import numpy as np,torch,cv2
from shared_model import HERE,OUT,Clip,WEIGHT
from shared_stream import StreamEncoder
from shared_live import decoder
from shared_data import TRAIN,TEST,VAL,digest
from shared_eval import dump,save
from geometry640_sensors import orbit_camera
from drive_surface import DriveView,overlay,Driver,ROOT

BASE=OUT/'loop'
JOBS=[(495711,'city','stop'),(495712,'town','restart'),(495713,'city','yield')]
YAWS=(-19,6,21)
STAMPS=(8,17,26,38,50)
class Stable(Driver):
    def __enter__(self):
        self.proc=subprocess.Popen(['node',str(HERE/'loop_policy.mjs')],stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE,text=True,encoding='utf8')
        return self

def exchange(proc,**msg):
    proc.stdin.write(json.dumps(msg)+'\n')
    proc.stdin.flush()
    return json.loads(proc.stdout.readline())

def changes(steps,key):
    seq=[r[key] for r in steps]
    return sum(a!=b for a,b in zip(seq,seq[1:]))

@torch.inference_mode()
def episode(job,d,steps,enc,net,complete):
    seed,world,task=job
    d.mkdir(parents=True,exist_ok=False)
    proc=subprocess.Popen(['node',str(HERE/'loop_traffic.mjs'),str(d),str(seed),world,task],
                           stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='utf8')
    decisions=[]
    try:
        meta=json.loads(proc.stdout.readline())
        frames=[]
        meta.update(seed=seed,type=world,frames=frames)
        with Stable() as driver:
            cmd=None
            for t in range(steps):
                frame=exchange(proc,controls=cmd)
                if frame.get('crash'):break
                frames.append(frame)
                cmd=dict(steer=0,throttle=0,brake=.5)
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
                start=time.perf_counter()
                s=enc.encode(clip,t,'day')
                backup=s['drive'].clone()
                plan=driver.plan(s['drive'],frame)
                cmd=plan['controls']
                assert 0<=cmd['throttle']<=1 and 0<=cmd['brake']<=1 and abs(cmd['steer'])<=1
                r=dict(t=t,speed=frame['can']['speed'],plan=plan,raw=plan['debug']['observed'] is not None,
                       stable=plan['debug']['reason']=='obstacle',views=[])
                decisions.append(r)
                scene=DriveView(s,net)
                fit=complete(s) if complete else None
                r['bodies']=fit.summary if fit else []
                for a in (YAWS if t in STAMPS else (6,)):
                    stem=f'{t}-{a}'
                    # Compare physical projections with the same camera. No wall cut in scoring.
                    layers=scene.reconstruct(a,cut=False)
                    bare=layers[0]
                    if fit:layers=fit.draw(layers,a)
                    rv=layers[0]
                    hud=overlay(a,layers,plan)[0]
                    files={k:save(d/f'{stem}-{k}.png',v)[1] for k,v in dict(before=bare,rv=rv,hud=hud).items()}
                    r['views'].append(dict(yaw=a,stem=stem,files=files))
                r['ms']=1000*(time.perf_counter()-start)
                assert torch.equal(backup,s['drive'])
                if t in STAMPS:
                    dump(d/f'{t}-predicted.json',r)
                    for view in r['views']:
                        P,K,_=orbit_camera(view['yaw'])
                        exchange(proc,pose=P.tolist(),f=float(K[0,0]),stem=view['stem'])
                if t%10==0:print(seed,t,round(r['speed'],2),plan['debug']['reason'],len(r['bodies']),flush=True)
        exchange(proc,end=True)
        dump(d/'index.json',meta)
        (d/'ranges.bin').write_bytes(b''.join((d/f'{j}.bin').read_bytes() for j in range(len(frames))))
        dump(d/'actions.json',decisions)
        audit=json.loads((d/'audit.json').read_text())
        history=audit.pop('audit')
        for r in decisions:
            if r['t']+1<len(history):assert r['plan']['controls']==history[r['t']+1]['cmd']
        audit.update(frames=len(frames),applied=len(history)-5,raw_switches=changes(decisions,'raw'),
                     stable_switches=changes(decisions,'stable'),last_speed=decisions[-1]['speed'],
                     max_speed=max(r['speed'] for r in decisions),cache_misses=enc.misses)
        dump(d/'summary.json',audit)
        print(seed,audit,flush=True)
    finally:
        proc.stdin.close()
        proc.wait(timeout=20)

def run():
    p=argparse.ArgumentParser()
    p.add_argument('--dev',action='store_true')
    p.add_argument('--skip-fit',action='store_true')
    p.add_argument('--name',default='holdout2')
    p.add_argument('--steps',type=int,default=56)
    args=p.parse_args()
    fit=None
    if not args.skip_fit:
        from loop_surface import VehicleLayer
        fit=VehicleLayer
    jobs=[(491101,'city','yield')] if args.dev else JOBS
    target=BASE/args.name
    target.mkdir(exist_ok=False,parents=True)
    assert not set(i for i,_,_ in jobs).intersection(TRAIN+TEST+VAL)
    paths=[HERE/k for k in ('loop_traffic.mjs','loop_policy.mjs','loop_second.py','shared_model.py','shared_stream.py',
                'drive_surface.py','shared_fast.py','stream_walls.py','../../../_audit/jev/src/gpu-lidar.js',
                '../../drive-harness/src/policy-bev-baseline.js','../../drive-harness/src/controller.js')]
    paths+=[WEIGHT,OUT/'rv.pt',ROOT/'hero.bin',ROOT/'geometry640_raster.dll']
    if fit:paths.append(HERE/'loop_surface.py')
    signature=lambda:{str(p):digest(p) for p in paths}
    lock=dict(signature=signature(),jobs=jobs,steps=args.steps,yaws=YAWS,stamps=STAMPS)
    dump(target/'lock.json',lock)
    net=decoder()
    enc=StreamEncoder()
    for j in jobs:
        episode(j,target/j[2],args.steps,enc,net,fit)
    assert lock['signature']==signature()
    dump(target/'complete.json',dict(lock=digest(target/'lock.json'),results={j[2]:digest(target/j[2]/'actions.json') for j in jobs}))
if __name__=='__main__':run()
