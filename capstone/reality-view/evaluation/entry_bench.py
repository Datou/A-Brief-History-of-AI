"""Paced and unpaced entry replay. One encoder call per CAN step, no picture inputs from the scorer."""
import argparse
import copy
import json
from time import perf_counter as clock, sleep

import cv2
import numpy as np
import torch
from entry_drive import BASE,Aisle,Clip,StreamEncoder,camera,dump
from shared_live import decoder
from rv_async import LatestView
from vehicle_display import Scene


def bind(x, stream):
    if isinstance(x, torch.Tensor) and x.is_cuda:
        x.record_stream(stream)
    elif isinstance(x,dict):
        for v in x.values():bind(v,stream)
    elif isinstance(x,(tuple,list)):
        for v in x:bind(v,stream)


class Display:
    def __init__(self,net,stream,delay):
        self.net=net
        self.stream=stream
        self.delay=delay
        self.scene=Scene(environment=True)
        self.frames=[]
        self.images={}

    @torch.inference_mode()
    def __call__(self,job):
        t,stamp,state,frame,policy,path,phase,elapsed,ready=job
        start=clock()
        with torch.cuda.stream(self.stream):
            self.stream.wait_event(ready)
            bind(state,self.stream)
            self.scene.update(state,frame)
            mid=clock()
            raw,hud=self.scene.parking(state,self.net,camera(elapsed),policy,path,phase)
            self.images[t]=hud.cpu().numpy()
            if self.delay:sleep(self.delay)
        end=clock()
        self.frames.append(dict(t=t,tracks=self.scene.tracks,update_ms=(mid-start)*1000,
                                draw_ms=(end-mid)*1000,age_ms=(end-stamp)*1000))


def stats(records,keys):
    return {k:np.round(np.percentile([r[k] for r in records],[50,95]),2).tolist() for k in keys}


@torch.inference_mode()
def replay(clip,rows,enc,net,mode,folder,delay=0.):
    folder.mkdir(parents=True,exist_ok=True)
    p=Aisle()
    p.limit=29.
    enc.reset()
    stream=torch.cuda.Stream() if mode!='serial' else torch.cuda.current_stream()
    view=Display(net,stream,delay)
    worker=LatestView(view) if mode!='serial' else None
    actions=[]
    start=clock()
    origin=None
    try:
        for r in rows:
            t=r['t']
            if mode=='paced':sleep(max(0,start+len(actions)/clip.hz-clock()))
            stamp=clock()
            f=clip.idx['frames'][t]
            s=enc.encode(clip,t,'day')
            phase,cmd,path=p.step(s,f)
            if p.reverse and origin is None:origin=t
            elapsed=0. if origin is None else (t-origin)/clip.hz
            assert (phase,cmd,path,elapsed)==(r['phase'],r['cmd'],r['path'],r['elapsed'])
            ready=torch.cuda.current_stream().record_event()
            sent=clock()
            job=(t,stamp,s,f,copy.copy(p),path,phase,elapsed,ready)
            if worker:worker.submit(job)
            else:view(job)
            actions.append(dict(t=t,drive_ms=(sent-stamp)*1000,step_ms=(clock()-stamp)*1000,
                                sent_s=sent-start))
        last=clock()
    finally:
        if worker:worker.close()
    end=clock()
    dropped=worker.dropped if worker else 0
    assert len(view.frames)+dropped==len(rows) and view.frames[-1]['t']==rows[-1]['t']
    assert list(view.images)==sorted(view.images)
    timing=dict(commands=len(actions),views=len(view.frames),dropped=dropped,extra_delay_ms=delay*1000,
                elapsed_s=end-start,command_hz=len(rows)/(last-start),render_hz=len(view.frames)/(end-start),
                gaps_over_200ms=int((np.diff([r['sent_s'] for r in actions])>.20001).sum()),
                drive_p50_p95=stats(actions,['drive_ms','step_ms']),
                rv_p50_p95=stats(view.frames,['age_ms','update_ms','draw_ms']))
    print(mode,timing,flush=True)
    dump(folder/'timing.json',timing)
    dump(folder/'actions.json',actions)
    dump(folder/'tracks.json',view.frames)
    for t,img in view.images.items():
        assert cv2.imwrite(str(folder/f'{t:03d}.png'),img[:,:,::-1])
    return timing


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--name',default='entry1')
    ap.add_argument('--dest',default='bench')
    ap.add_argument('--modes',nargs='+',choices=['serial','async','paced'],default=['serial','async','paced'])
    ap.add_argument('--delay-ms',type=float,default=0.)
    args=ap.parse_args()
    d=BASE/args.name
    rows=json.loads((d/'path.json').read_text())
    clip=Clip(d)
    enc,net=StreamEncoder(),decoder()
    root=d/args.dest
    replay(clip,rows[:3],enc,net,'serial',root/'warm')
    results={m:replay(clip,rows,enc,net,m,root/m,args.delay_ms/1000) for m in args.modes}
    dump(root/'summary.json',results)

