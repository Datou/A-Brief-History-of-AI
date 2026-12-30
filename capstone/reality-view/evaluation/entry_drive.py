"""Drive in from the approach road. The switch follows the reverse command."""
from pathlib import Path
import argparse, json, subprocess, math
import numpy as np
import torch
from aisle_run import BASE,HERE,Clip,Aisle,StreamEncoder,exchange,dump,digest
from geometry640_sensors import orbit_camera

def camera(elapsed):
    t=float(np.clip(elapsed/.8,0,1))
    k=t*t*(3-2*t)
    # Follow an arc so the car stays in frame throughout the transition.
    a=math.radians(17.31+(90-17.31)*k)
    distance=18.58+(24.4-18.58)*k
    return orbit_camera(0.,back_m=distance*math.cos(a),up_m=distance*math.sin(a),pitch_deg=10+80*k)

@torch.inference_mode()
def collect(d,seed,side,layout='plain'):
    d.mkdir(parents=True,exist_ok=False)
    enc=StreamEncoder()
    policy=Aisle()
    policy.limit=29.
    switch=None
    rows=[]
    with subprocess.Popen(['node',str(HERE/'entry_sim.mjs'),str(d),str(seed),'city',side,layout],
                         stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='utf8') as proc:
        meta=json.loads(proc.stdout.readline())
        frames=[]
        meta.update(seed=seed,type='city',frames=frames)
        cmd=None
        try:
            for t in range(155):
                frame=exchange(proc,controls=cmd)
                if frame.get('crash'):break
                frames.append(frame)
                cmd=dict(steer=0,throttle=0,brake=.7)
                if t<4:continue
                if t==4:
                    dump(d/'index.json',meta)
                    (d/'ranges.bin').write_bytes(b''.join((d/f'{j}.bin').read_bytes() for j in range(5)))
                    clip=Clip(d)
                    clip.idx=meta
                    clip.ranges=list(clip.ranges.copy())
                else:clip.ranges.append(np.fromfile(d/f'{t}.bin',np.uint16).reshape(128,1024))
                clip.n=len(frames)
                state=enc.encode(clip,t,'day')
                phase,cmd,path=policy.step(state,frame)
                if policy.reverse and switch is None:switch=t
                elapsed=(t-switch)/meta['hz'] if switch is not None else 0
                P,K,spec=camera(elapsed)
                row=dict(t=t,phase=phase,x=policy.x,y=policy.y,theta=policy.theta,cmd=cmd,bay=policy.bay,
                         elapsed=elapsed,pitch=spec['pitch_down_deg'],path=path)
                rows.append(row)
                if layout=='landscape' and (t%5==0 or phase=='parked' or 0<elapsed<=.8 or t==4):
                    exchange(proc,pose=P.tolist(),f=float(K[0,0]),stem=f'{t:03d}')
                if t%10==0 or (len(rows)>1 and phase!=rows[-2]['phase']):
                    print(t,phase,round(policy.x,2),round(policy.y,2),round(row['pitch'],2),flush=True)
                if policy.settled>=8 or (phase in ('obstacle','no_clear_bay') and abs(frame['can']['speed'])<.01):break
            exchange(proc,end=True)
        finally:proc.stdin.close()
    dump(d/'index.json',meta)
    (d/'ranges.bin').write_bytes(b''.join((d/f'{j}.bin').read_bytes() for j in range(len(frames))))
    dump(d/'path.json',rows)
    audit=json.loads((d/'audit.json').read_text())
    score=audit['parking']
    for r in rows[:-1]:assert r['cmd']==audit['audit'][r['t']+1]['cmd']
    score.update(crash=audit['crash'],switch=switch,last=rows[-1]['phase'])
    dump(d/'result.json',score)
    print(score,flush=True)
    assert score['stopped'] and score['last']=='parked' and score['clearance']>0 and not score['crash']

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--name',default='entry1')
    ap.add_argument('--side',default='right',choices=['left','right'])
    ap.add_argument('--seed',type=int,default=552819)
    ap.add_argument('--layout',choices=['plain','landscape'],default='plain')
    a=ap.parse_args()
    collect(BASE/a.name,a.seed,a.side,a.layout)

