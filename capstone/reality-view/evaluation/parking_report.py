"""Check sensor-only parking episodes, then score and publish native resolution views."""
import json, subprocess, sys
from pathlib import Path
import cv2
import numpy as np
from shared_data import OUT, digest, TRAIN, TEST, VAL
from shared_score import sheet
from shared_eval import dump
from gap_audit import read

def movie(folder, frames):
    path = folder/'parking.mp4'
    args = ['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1280x400',
            '-framerate','5','-i','pipe:0','-an','-c:v','libx264','-crf','14','-pix_fmt','yuv420p',
            '-movflags','+faststart',str(path)]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as ff:
        with ff.stdin:
            for d, r in frames:
                canvas = np.full((400,1280,3),[42,29,21],np.uint8)
                for j, k in enumerate(('rv','hud')):
                    canvas[40:,640*j:640*(j+1)] = cv2.imread(str(d/f"{r['t']:03d}-{k}.png"))
                for x,label in [(12,f"RV    /    {d.name}    f{r['t']:02d}    pitch {r['angle']:.0f} deg"),
                                (652,f"HUD    /    {r['phase']}    {r['can']['speed']:+.2f} m/s")]:
                    cv2.putText(canvas,label,(x,26),cv2.FONT_HERSHEY_SIMPLEX,.57,(235,237,222),1,cv2.LINE_AA)
                ff.stdin.write(canvas.tobytes())
        assert ff.wait()==0
    cap = cv2.VideoCapture(str(path))
    assert cap.get(cv2.CAP_PROP_FPS)==5
    for _ in frames:
        ok,pic=cap.read()
        assert ok and pic.shape==(400,1280,3)
    assert not cap.read()[0]
    cap.release()

def load(p):
    return json.loads(p.read_text(encoding='utf-8'))

def report(root,baseline=None):
    lock=load(root/'lock.json')
    done=load(root/'complete.json')
    assert done['lock']==digest(root/'lock.json')
    for k,v in lock['signature'].items():
        assert digest(Path(k))==v,k
    runs,views,frames,checks={},{},[],{}
    for seed,task in lock['jobs']:
        assert seed not in set(TRAIN+VAL+TEST+(519901,519902))
        d=root/task
        assert done['runs'][task]==digest(d/'records.json')
        records=load(d/'records.json')
        audit=load(d/'audit.json')
        score=load(d/'result.json')
        assert load(d/'index.json')['seed']==seed
        for k,v in audit['parking'].items():
            assert score[k]==v
        assert score['last']==records[-1]['phase'] and score['crash']==audit['crash']
        assert len(audit['audit'])==score['applied']+5
        for name in ['records.json','audit.json','result.json','index.json']:
            checks[task+'/'+name]=digest(d/name)
        views[task]=[]
        for i,r in enumerate(records,4):
            assert r['t']==i and audit['audit'][i]['speed']==r['can']['speed']
            if i+1<len(audit['audit']):
                assert r['controls']==audit['audit'][i+1]['cmd']
            frames.append((d,r))
            def file(k):
                return d/f'{i:03d}-{k}.png'
            for k,v in r['files'].items():
                assert digest(file(k))==v
            if i not in [4,8,12,20,30,40,50,60,70,80,90,100] and i!=records[-1]['t']:
                continue
            assert load(d/f'{i:03d}-prediction.json')==r
            gt=read(file('rgb'))
            mask=read(file('mask'))[:,:,0]
            assert gt.shape==(360,640,3) and set(np.unique(mask))<={0,1,2}
            error=np.abs(read(file('rv')).astype(float)-gt).mean(2)/255
            for k in ('rgb','mask'):
                checks[task+'/'+file(k).name]=digest(file(k))
            views[task].append(dict(t=i,phase=r['phase'],angle=round(r['angle']),speed=r['can']['speed'],
                full=error.mean(),vehicle=error[mask==1].mean() if (mask==1).any() else None))
            if baseline:
                checks[task+'/'+file('before').name]=digest(file('before'))
                baseline.score(views[task][-1],file,gt,mask,error)
        runs[task]=dict(seed=seed,**score)
        sheet(d/'comparison.png',[(('RV  /  no ego',file('rv')),('Simulator  /  no ego',file('rgb'))),
             (('Automatic overhead view  /  f12',d/'012-hud.png'),(f"Final display  /  f{i}",file('hud')))])
    if (root/'verified.json').exists():
        assert load(root/'verified.json')==checks
    else:
        dump(root/'verified.json',checks)
    movie(root,frames)
    data=dict(runs=runs,views=views,frames=len(frames))
    if baseline:
        data['changes']=baseline.summary(views)
    else:
        data.update(bench=load(root/'bench.json'),paced=load(root/'paced.json'))
    dump(root/'summary.json',data)
    template=Path(__file__).with_name('parking_report.html').read_text(encoding='utf-8')
    (root/'index.html').write_text(template.replace('/*DATA*/',json.dumps(data)),encoding='utf-8')
    print(len(frames),'verified frames,',sum(map(len,views.values())),'paired views')
    if not all(s['passed'] for s in runs.values()):
        raise SystemExit('Parking gate failed. Review summary.json.')

if __name__=='__main__':
    report(OUT/'parking'/sys.argv[1])
