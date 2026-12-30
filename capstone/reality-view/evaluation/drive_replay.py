"""Single shared sensor pass, offline driving actions, separate display compositor."""
import argparse,subprocess,time
from pathlib import Path
import cv2
import torch
import numpy as np
from shared_model import Clip,OUT
from shared_live import decoder
from shared_stream import StreamEncoder
from stream_walls import MODES
from shared_eval import dump
from drive_surface import DriveView,Driver,overlay,HEIGHT,ROOT

DEFAULT=OUT/'people/aligned-482321-city'

class Replay:
    def __init__(self,driver,clip):
        self.enc,self.net=StreamEncoder(),decoder()
        self.clip,self.driver=clip,driver
        self.t=self.key=None

    @torch.inference_mode()
    def get(self,t,a,mode,cut,height):
        if self.t!=t:
            s=self.enc.encode(self.clip,t,'day')
            self.drive=s['drive'].clone()
            self.plan=self.driver.plan(s['drive'],self.clip.idx['frames'][t])
            self.view=DriveView(s,self.net)
            self.t=t
        if self.key!=(t,a,mode,cut):
            self.layers=self.view.reconstruct(a,mode,cut)
            self.key=(t,a,mode,cut)
        hud,ego,alpha=overlay(a,self.layers,self.plan,height)
        assert torch.equal(self.drive,self.view.state['drive'])
        assert torch.equal(hud[self.layers[1]],ego[self.layers[1]])
        return [self.layers[0],ego,hud]

def bgr(image):
    return image.cpu().numpy()[:,:,::-1].copy()

def movie(run,path,args):
    path.parent.mkdir(exist_ok=True,parents=True)
    cmd=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1280x392',
        '-framerate',str(run.clip.hz),'-i','pipe:0','-an','-c:v','libx264','-crf','15','-pix_fmt','yuv420p',
        '-movflags','+faststart',str(path)]
    records=[]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as ff:
        try:
            for t in range(args.start,run.clip.n):
                a=round(args.yaw+args.sweep*(1-np.cos(2*np.pi*(t-args.start)/max(1,run.clip.n-args.start-1)))*.5,2)
                start=time.perf_counter()
                rv,ego,hud=run.get(t,a,args.mode,True,args.height)
                image=np.full((392,1280,3),[42,29,21],np.uint8)
                image[32:,:640]=bgr(rv)
                image[32:,640:]=bgr(hud)
                dt=1000*(time.perf_counter()-start)
                plan=run.plan
                records.append(dict(frame=t,yaw=float(a),ms=dt,plan=plan))
                end=plan['action']['trajectory'][-1][1]
                for x,label in [(12,f'RV   /   no display layers     f{t:02d}    {a:+.1f} deg'),
                                (652,f"Display    /    {plan['debug']['reason']}    /    3 s plan    {end:.1f} m ahead")]:
                    cv2.putText(image,label,(x,22),cv2.FONT_HERSHEY_SIMPLEX,.53,(235,237,222),1,cv2.LINE_AA)
                ff.stdin.write(image.tobytes())
        finally:ff.stdin.close()
        if ff.wait():raise RuntimeError('Video encoding failed')
    verify=cv2.VideoCapture(str(path))
    count=0
    while True:
        ok,image=verify.read()
        if not ok:break
        assert image.shape==(392,1280,3)
        count+=1
    verify.release()
    assert count==len(records)
    timing=np.percentile([r['ms'] for r in records],[50,95]).tolist()
    dump(path.with_suffix('.json'),dict(clip=run.clip.dir.name,height=args.height,p50_p95_ms=timing,records=records))
    print(path,count,timing,flush=True)

def live(run,args):
    window='RV | drag: orbit | Space: pause | E: layers | W: walls | C: cut | Esc: exit'
    cv2.namedWindow(window,cv2.WINDOW_AUTOSIZE)
    t,a,paused,mode=args.start,args.yaw,args.paused,args.mode
    drag,last=None,None
    layer,cut=2,True
    due=time.monotonic()
    def mouse(event,x,y,flags,_):
        nonlocal a,drag
        if event==cv2.EVENT_LBUTTONDOWN:drag=x,a
        if event==cv2.EVENT_LBUTTONUP:drag=None
        if drag and flags&cv2.EVENT_FLAG_LBUTTON:a=(drag[1]+(x-drag[0])*.5+180)%360-180
    cv2.setMouseCallback(window,mouse)
    try:
        while True:
            if last!=(t,a,mode,cut,layer):
                if last is None or last[0]!=t:due=max(due+1/run.clip.hz,time.monotonic()+.01)
                last=t,a,mode,cut,layer
                picture=run.get(t,a,mode,cut,args.height)[layer]
                cv2.setWindowTitle(window,f"{window} | f{t} {a:+.1f} {mode} {run.plan['debug']['reason']}")
                cv2.imshow(window,bgr(picture))
            key=cv2.waitKey(4)&255
            if key in (27,ord('q')) or cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)<1:break
            if key==32:paused=not paused;due=time.monotonic()
            if key==ord('e'):layer=(layer+1)%3
            if key==ord('c'):cut=not cut
            if key==ord('w'):mode=MODES[(MODES.index(mode)+1)%3];cut=True
            if not paused and time.monotonic()>=due:t=t+1 if t+1<run.clip.n else 4
    finally:cv2.destroyAllWindows()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--clip',type=Path,default=DEFAULT)
    p.add_argument('--height',type=float,default=HEIGHT)
    p.add_argument('--yaw',type=float,default=23.)
    p.add_argument('--sweep',type=float,default=49.)
    p.add_argument('--start',type=int,default=4)
    p.add_argument('--mode',choices=MODES,default='road')
    p.add_argument('--paused',action='store_true')
    p.add_argument('--video',type=Path)
    args=p.parse_args()
    clip=Clip(args.clip)
    if not 4<=args.start<clip.n or not 0<args.height<2:p.error('Invalid frame or height')
    with Driver() as driver:
        run=Replay(driver,clip)
        if args.video:movie(run,args.video,args)
        else:live(run,args)
