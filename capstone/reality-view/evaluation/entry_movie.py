"""Render a continuous 640x360 HUD-only video, no simulator reference images."""
import argparse
import json
import subprocess
import cv2
import numpy as np
import torch
from entry_drive import BASE,Aisle,Clip,StreamEncoder,camera,dump
from shared_live import decoder
from aisle_contact import contact_view

def encode(d,rows,hz,rate):
    dst=d/('parking-rv.mp4' if rate==1 else 'parking-rv-3x.mp4')
    args=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','640x360',
          '-framerate',str(hz*rate),'-i','pipe:0','-an','-c:v','libx264','-crf','13',
          '-pix_fmt','yuv420p','-movflags','+faststart',str(dst)]
    with subprocess.Popen(args,stdin=subprocess.PIPE) as ff:
        with ff.stdin:
            for r in rows:
                frame=cv2.imread(str(d/f"{r['t']:03d}.png"))
                assert frame.shape==(360,640,3)
                ff.stdin.write(frame.tobytes())
        assert not ff.wait()
    cap=cv2.VideoCapture(str(dst))
    assert abs(cap.get(cv2.CAP_PROP_FPS)-hz*rate)<1e-4
    for r in rows:
        ok,f=cap.read()
        assert ok and f.shape==(360,640,3)
    assert not cap.read()[0]
    cap.release()
    print(dst,len(rows),len(rows)/(hz*rate))

@torch.inference_mode()
def render(d,common=False,environment=False):
    rows=json.loads((d/'path.json').read_text())
    dest=d/('environment' if environment else 'shared' if common else 'switch')
    dest.mkdir(exist_ok=True)
    clip=Clip(d)
    p=Aisle()
    p.limit=29.
    enc=StreamEncoder()
    net=decoder()
    if common:
        from vehicle_display import Scene
        scene=Scene(environment=environment,occlusion_memory=environment)
    events={}
    switch=None
    for r in rows:
        t=r['t']
        f=clip.idx['frames'][t]
        s=enc.encode(clip,t,'day')
        phase,cmd,path=p.step(s,f)
        assert phase==r['phase'] and cmd==r['cmd'] and r['path']==path
        if phase not in events:events[phase]=(t-4)/clip.hz
        if p.reverse and switch is None:switch=t
        elapsed=(t-switch)/clip.hz if switch is not None else 0.
        assert elapsed==r['elapsed']
        cam=camera(elapsed)
        if common:
            scene.update(s,f)
            raw,hud=scene.parking(s,net,cam,p,path,phase)
            assert cv2.imwrite(str(dest/f"{t:03d}-raw.png"),raw.cpu().numpy()[:,:,::-1])
        else:
            raw,hud=contact_view(s,net,cam,p,path)
        assert cv2.imwrite(str(dest/f"{t:03d}.png"),hud.cpu().numpy()[:,:,::-1])
    for rate in (1,3):encode(dest,rows,clip.hz,rate)
    dump(dest/'events.json',dict(events=events,frames=len(rows),hz=clip.hz))
    print(events)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--name',default='entry1')
    ap.add_argument('--common',action='store_true')
    ap.add_argument('--environment',action='store_true')
    args=ap.parse_args()
    render(BASE/args.name,args.common or args.environment,args.environment)

