"""Stack the filmed FV display and an entry_movie run. No interpolation of motion."""
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Calibrated to the filmed display in the supplied 568x320 reference.
# Track zoom with a single scale for both axes. Exclude the bottom dock.
ZOOM = [(0,208,90),(1.58,208,90),(1.8,212,88),(2.,218,86),
        (2.25,227,83),(2.5,237,80),(2.75,246,76),(2.92,248,76),(10.55,248,76)]
PIVOT = 4.921583  # last level chase frame before the camera rises
END = 10.55
FPS = 30

def crop_reference(src):
    cmd=['ffprobe','-v','error','-select_streams','v:0','-show_entries',
         'frame=best_effort_timestamp_time','-of','json',str(src)]
    pts=[float(f['best_effort_timestamp_time']) for f in json.loads(subprocess.check_output(cmd))['frames']]
    cap=cv2.VideoCapture(str(src))
    crops=[]
    times,widths,tops=np.array(ZOOM).T
    for ts in pts:
        if ts>END: break
        ok,im=cap.read()
        if not ok or im.shape[:2]!=(320,568): raise ValueError('Unexpected reference format')
        w=np.interp(ts,times,widths)
        y=np.interp(ts,times,tops)
        scale=w/640.
        mat=np.float32([[scale,0,285.5-319.5*scale],[0,scale,y]])
        crops.append(cv2.warpAffine(im,mat,(640,360),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP))
    cap.release()
    if pts[len(crops)-1]<END-.05: raise ValueError('Reference ended early')
    return np.array(pts[:len(crops)]),crops

def ribbon(title,info,color,fonts):
    canvas=Image.new('RGB',(640,40),'#101B29')
    draw=ImageDraw.Draw(canvas)
    draw.rounded_rectangle((14,10,18,30),2,fill=color)
    draw.text((30,18),title,font=fonts[0],fill='#F6F9FF',anchor='lm')
    draw.text((624,18),info,font=fonts[1],fill=color,anchor='rm')
    return np.asarray(canvas)[:,:,::-1]

def stack(src,run,font):
    info=json.loads((run/'events.json').read_text())
    hz=info['hz']
    path=json.loads((run.parent/'path.json').read_text())
    anchor=next(i for i,r in enumerate(path) if r['elapsed']>0)-1
    start=PIVOT-anchor/hz/3
    if start<0 or len(path)!=info['frames']:raise ValueError('Unexpected entry sequence')
    pts,top=crop_reference(src)
    bottom=[cv2.imread(str(run/f"{r['t']:03d}.png")) for r in path]
    assert all(im is not None and im.shape==(360,640,3) for im in bottom)
    fonts=[ImageFont.truetype(str(font),n) for n in (18,16)]
    phases={'search':'寻找车位','stage':'已选车位','shift':'准备倒车','turn':'倒车转向',
            'insert':'倒车入位','braking':'制动','parked':'已停稳'}
    for speed in (1,3):
        dest=run/f'fv-rv-{speed}x.mp4'
        count=round((END-start)*3*FPS/speed)
        cmd=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','640x800',
             '-framerate',str(FPS),'-i','pipe:0','-an','-c:v','libx264','-crf','14',
             '-pix_fmt','yuv420p','-movflags','+faststart',str(dest)]
        seen=set()
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as ff:
            with ff.stdin:
                for i in range(count):
                    t=i*speed/FPS
                    ts=start+t/3
                    j=int(np.searchsorted(pts,ts+1e-6,side='right'))-1
                    k=i*speed*hz//FPS
                    hold=k>=len(path)
                    k=min(k,len(path)-1)
                    seen.add(k)
                    phase='停稳后定格' if hold else phases[path[k]['phase']]
                    a=ribbon('FSD FV    /    中控实拍',f'原片 {ts:05.2f} s     ·     '+('原片速度  3×' if speed==3 else '原片慢放  1/3'),'#87E4D4',fonts)
                    b=ribbon('Reality View    /    仿真',f'{phase}     ·     {k/hz:04.1f} s     ·     {speed}×','#8EC8FF',fonts)
                    frame=np.vstack([a,top[j],b,bottom[k]])
                    if speed==1 and i==round((anchor/hz+.8)*FPS):
                        assert cv2.imwrite(str(run/'fv-rv-preview.png'),frame)
                    ff.stdin.write(frame.tobytes())
            if ff.wait():raise RuntimeError('ffmpeg failed')
        assert len(seen)==len(path)
        cap=cv2.VideoCapture(str(dest))
        for _ in range(count):
            ok,im=cap.read()
            assert ok and im.shape==(800,640,3)
        assert not cap.read()[0]
        cap.release()
        print(dest,count,count/FPS)
    (run/'fv-rv-sync.json').write_text(json.dumps(dict(reference_start=start,reference_end=END,
        reference_pivot=PIVOT,reference_speed_label=3,rv_pivot=anchor/hz,rv_fps=hz,
        rv_frames=len(path),rv_hold_from=len(path)/hz,crop_keys=ZOOM),indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--reference',type=Path,required=True)
    ap.add_argument('--run',type=Path,required=True)
    ap.add_argument('--font',type=Path,default=Path('C:/Windows/Fonts/msyh.ttc'))
    args=ap.parse_args()
    stack(args.reference,args.run,args.font)

