"""Continuous 5 Hz sensor playback, interactive orbit, and reproducible MP4 export."""
import argparse,subprocess,time
from pathlib import Path
import cv2,torch,numpy as np
from stream_eval import IDS,directory,Clip,decoder,StreamEncoder
from stream_detail import DetailScene
from stream_walls import RoadScene,MODES

@torch.inference_mode()
def movie(clip,path,quality,mode):
    enc=StreamEncoder()
    net=decoder()
    path.parent.mkdir(parents=True,exist_ok=True)
    cmd=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1280x392',
         '-framerate',str(clip.hz),'-i','pipe:0','-an','-c:v','libx264','-crf','15','-pix_fmt','yuv420p',
         '-movflags','+faststart',str(path)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as ff:
        try:
            for t in range(4,clip.n):
                a=round(19+80*(1-np.cos(2*np.pi*(t-4)/(clip.n-5)))/2,2)
                s=enc.encode(clip,t,'day')
                backup=s['drive'].clone()
                scene=RoadScene(s,net)
                raw,local,_=scene.render(a,'local')
                b=(raw if mode=='local' and not quality else local).cpu().numpy()[:,:,::-1]
                after=DetailScene(s,net).render(a) if quality else scene.render(a,mode)
                y=after[1].cpu().numpy()[:,:,::-1]
                assert torch.equal(backup,s['drive'])
                img=np.empty((392,1280,3),np.uint8)
                img[:32]=[39,30,23]
                img[32:,:640]=b
                img[32:,640:]=y
                right={'road':'Hide blocking structures','local':'Local cut','all':'Hide all structures'}[mode]
                for x,title in [(12,'No cut' if mode=='local' and not quality else 'Local cut'),
                                (652,'Detail experiment' if quality else right)]:
                    cv2.putText(img,f'{title}     f{t:02}   {a:+.1f} deg',(x,22),cv2.FONT_HERSHEY_SIMPLEX,.55,(235,236,229),1,cv2.LINE_AA)
                ff.stdin.write(img.tobytes())
        finally: ff.stdin.close()
        if ff.wait(): raise RuntimeError('Video encoding failed')
    verify=cv2.VideoCapture(str(path))
    count=0
    while True:
        ok,img=verify.read()
        if not ok:break
        assert img.shape==(392,1280,3)
        count+=1
    verify.release()
    if count!=clip.n-4:raise ValueError(count)
    print(path,count,flush=True)

@torch.inference_mode()
def interactive(clip,quality,mode,angle,t,paused):
    enc,net=StreamEncoder(),decoder()
    title='RV | drag: orbit | Space: pause | C: cut | W: walls | D: detail | Esc: exit'
    cv2.namedWindow(title,cv2.WINDOW_AUTOSIZE)
    drag=None
    def mouse(event,x,y,flags,_):
        nonlocal angle,drag
        if event==cv2.EVENT_LBUTTONDOWN: drag=x,angle
        if event==cv2.EVENT_LBUTTONUP: drag=None
        if drag and flags&cv2.EVENT_FLAG_LBUTTON:angle=(drag[1]+(x-drag[0])*.5+180)%360-180
    cv2.setMouseCallback(title,mouse)
    enabled,last=True,None
    due=time.monotonic()
    try:
        while True:
            if last!=(angle,t,enabled,quality,mode):
                if last is None or last[1]!=t:
                    state=enc.encode(clip,t,'day')
                    due=max(due+1/clip.hz,time.monotonic()+.01)
                if last is None or last[1]!=t or last[3]!=quality:
                    scene=(DetailScene if quality else RoadScene)(state,net)
                last=angle,t,enabled,quality,mode
                b,a,_=scene.render(angle) if quality else scene.render(angle,mode if enabled else 'local')
                name=('detail' if quality else mode) if enabled else 'off'
                cv2.setWindowTitle(title,f'{title} | {name} | f{t} {angle:+.1f} deg')
                cv2.imshow(title,(a if enabled else b).cpu().numpy()[:,:,::-1].copy())
            key=cv2.waitKey(4)&255
            if key in (27,ord('q')) or cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)<1:break
            if key==32:paused=not paused;due=time.monotonic()
            if key==ord('c'):enabled=not enabled
            if key==ord('d'):quality=not quality
            if key==ord('w'):
                mode=MODES[(MODES.index(mode)+1)%len(MODES)]
                enabled,quality=True,False
            if not paused and time.monotonic()>=due:t=t+1 if t+1<clip.n else 4
    finally:cv2.destroyAllWindows()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--clip',type=Path,default=directory(IDS[0]))
    p.add_argument('--detail',action='store_true')
    p.add_argument('--mode',choices=MODES,default='road')
    p.add_argument('--yaw',type=float,default=19.)
    p.add_argument('--start',type=int,default=4)
    p.add_argument('--paused',action='store_true')
    p.add_argument('--video',type=Path)
    args=p.parse_args()
    clip=Clip(args.clip)
    if args.video:movie(clip,args.video,args.detail,args.mode)
    else:interactive(clip,args.detail,args.mode,args.yaw,args.start,args.paused)
