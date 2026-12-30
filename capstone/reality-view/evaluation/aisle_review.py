"""Independent checks of the physical receipts plus a before/after clip for the development sequence."""
from pathlib import Path
import sys,subprocess
import cv2
import numpy as np
from parking_report import load, dump, OUT

BASE=OUT/'aisle'

def audit(root):
    out={}
    for seed,task in load(root/'lock.json')['jobs']:
        d=root/task
        records=load(d/'records.json')
        sim=load(d/'audit.json')
        frames=sim['audit']
        assert len(frames)==len(records)+4 and not sim['crash']
        speed=np.array([f['speed'] for f in frames])
        yaw=np.unwrap([f['h'] for f in frames])
        turn=float(np.degrees(yaw[-1]-yaw[0]))
        assert abs(speed[-1])<.01 and np.max(np.abs(np.diff([f['t'] for f in frames])-.2))<1e-5
        first=next((r['t'] for r in records if r['detected']),None)
        report=dict(seed=seed,selection_frame=first,turn_deg=turn,applied=len(frames)-5,
                    speed_peak=float(abs(speed).max()),stop_frame=records[-1]['t'])
        for row in records[:-1]:
            assert row['controls']==frames[row['t']+1]['cmd']
        if task=='full':
            assert first is None and speed.min()>=0 and abs(turn)<1
            assert records[-1]['phase']=='no_clear_bay'
        else:
            rev=next(r['t'] for r in records if r['controls']['throttle']<0)
            assert first is not None and first<rev and np.all(abs(speed[rev-3:rev+1])<.01)
            assert np.all(speed[rev:]<=0) and speed.min()<-1.
            assert abs(turn-(-90 if task=='right' else 90))<5
            assert records[-1]['phase']=='parked'
            report.update(reverse_command=rev,stationary_before_shift=True)
        out[task]=report
    dump(root/'motion.json',out)
    print(out)

def clip():
    old=BASE/'dev1'/'right'
    new=BASE/'contact'
    records=load(old/'records.json')
    path=new/'comparison.mp4'
    args=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1280x400',
          '-framerate','5','-i','pipe:0','-an','-c:v','libx264','-crf','14','-pix_fmt','yuv420p',
          '-movflags','+faststart',str(path)]
    with subprocess.Popen(args,stdin=subprocess.PIPE) as ff:
        with ff.stdin:
            for r in records:
                canvas=np.full((400,1280,3),[42,29,21],np.uint8)
                for j,(folder,title) in enumerate([(old,'Original'),(new,'Two-sided tracking + contact')]):
                    canvas[40:,640*j:640*(j+1)]=cv2.imread(str(folder/f"{r['t']:03d}-hud.png"))
                    cv2.putText(canvas,f"{title}    /    frame {r['t']}    {r['phase']}",(12+j*640,26),
                                cv2.FONT_HERSHEY_SIMPLEX,.57,(235,237,222),1,cv2.LINE_AA)
                ff.stdin.write(canvas.tobytes())
        assert ff.wait()==0
    cap=cv2.VideoCapture(str(path))
    assert cap.get(cv2.CAP_PROP_FPS)==5
    for _ in records:
        ok,pic=cap.read()
        assert ok and pic.shape==(400,1280,3)
    assert not cap.read()[0]
    cap.release()
    print('Verified',len(records),'paired frames')

if __name__=='__main__':
    if sys.argv[1]=='--clip':clip()
    else:audit(BASE/sys.argv[1])

