"""Audit commands and paired measurements after the simulation process has exited."""
import sys,json,subprocess
import cv2,numpy as np
from pathlib import Path
from shared_data import OUT,digest
from shared_eval import dump
from shared_score import sheet
from gap_audit import read

def score(d):
    load=lambda path:json.loads(path.read_text())
    done=load(d/'complete.json')
    lock=load(d/'lock.json')
    assert digest(d/'lock.json')==done['lock']
    for k,v in lock['signature'].items():assert digest(Path(k))==v
    output={}
    pairs=[]
    samples=[]
    gallery=[]
    series={}
    for seed,world,job in lock['jobs']:
        folder=d/job
        assert digest(folder/'actions.json')==done['results'][job]
        rows=load(folder/'actions.json')
        series[job]=[dict(t=r['t'],speed=round(r['speed'],3),
                     ahead=round(r['plan']['action']['trajectory'][-1][1],2),
                     brake=round(r['plan']['controls']['brake'],3),
                     throttle=round(r['plan']['controls']['throttle'],3)) for r in rows]
        audit=load(folder/'audit.json')
        summary=load(folder/'summary.json')
        assert summary['frames']==len(rows)+4
        assert len(audit['audit'])==summary['applied']+5
        first=next((r['t'] for r in rows if r['speed']>1.),None)
        stop=next((r['t'] for r in rows if first and r['t']>first and r['speed']<.1),None)
        resume=next((r['t'] for r in rows if stop and r['t']>stop and r['speed']>1.),None)
        summary.update(stop=stop,resume=resume,full_run=len(rows)==lock['steps']-4)
        summary['speed_at_stop']=next((r['speed'] for r in rows if r['t']==stop),None)
        summary['speed_delta_max']=float(np.abs(np.diff([r['speed'] for r in rows])).max())
        summary['matched_feedback']=0
        selected=[]
        for r in rows:
            t=r['t']
            if t+1<len(audit['audit']):
                assert r['plan']['controls']==audit['audit'][t+1]['cmd']
                assert r['speed']==audit['audit'][t]['speed']
                summary['matched_feedback']+=1
            if t not in lock['stamps']:continue
            assert load(folder/f'{t}-predicted.json')==r
            for v in r['views']:
                a=v['yaw']
                stem=v['stem']
                file=lambda k:folder/f'{stem}-{k}.png'
                for k,h in v['files'].items():assert digest(file(k))==h
                gt=read(file('rgb')).astype(float)
                assert gt.shape==(360,640,3)
                c=read(file('mask'))[:,:,0]
                assert set(np.unique(c)).issubset({0,1,2})
                car=(c==1).astype(np.uint8)
                masks=dict(vehicle=car>0,interior=cv2.erode(car,np.ones((5,5),np.uint8))>0,
                    contour=cv2.morphologyEx(car,cv2.MORPH_GRADIENT,np.ones((5,5),np.uint8))>0,
                    person=c==2,full=c>=0,background=c==0)
                shots=[read(file(k)) for k in ('before','rv')]
                err=[np.abs(x-gt).mean(2)/255 for x in shots]
                diff=np.any(shots[0]!=shots[1],2)
                metrics={k:[int(m.sum()),*[float(e[m].sum()) for e in err]] for k,m in masks.items()}
                selected.append(dict(seed=seed,frame=t,yaw=a,metrics=metrics,changed=int(diff.sum()),
                    person_change=int((diff&(c==2)).sum()),fit=len(r['bodies'])))
                label=f'{job}  /  f{t}  /  {a:+} deg'
                sheet(file('compare'),[(('Before completion',file('before')),('3D completion',file('rv'))),
                        (('Simulator  /  no ego',file('rgb')),(label+'  /  display',file('hud')))])
                gallery.append(dict(seed=seed,task=job,t=t,yaw=a,stem=job+'/'+stem,
                    speed=round(r['speed'],2),ahead=round(r['plan']['action']['trajectory'][-1][1],2)))
        samples.extend(selected)
        output[job]=dict(summary=summary,scores=aggregate(selected))
        print(job,summary,flush=True)
        pairs.extend((job,folder,r) for r in rows)
    metrics=aggregate(samples)
    print(metrics,flush=True)
    dump(d/'scores.json',dict(summary=metrics,runs=output,views=samples))
    template=Path(__file__).with_name('loop_report.html').read_text(encoding='utf8')
    (d/'index.html').write_text(template.replace('/*ROWS*/',json.dumps(gallery)).replace(
        '/*DRIVE*/',json.dumps(series)),encoding='utf8')
    movie(d,pairs,lock['yaws'][1] if 17 not in lock['yaws'] else 17)

def aggregate(rows):
    result={}
    for key in rows[0]['metrics']:
        n,x,y=np.sum([r['metrics'][key] for r in rows],0)
        if n:result[key]=dict(pixels=int(n),before=x/n,after=y/n,change=(y/x-1) if x else None,
            better=sum(r['metrics'][key][1]>r['metrics'][key][2] for r in rows),
            worse=sum(r['metrics'][key][1]<r['metrics'][key][2] for r in rows))
    return result

def movie(d,pairs,yaw):
    path=d/'loop.mp4'
    cmd=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1280x400',
        '-framerate','5','-i','pipe:0','-an','-c:v','libx264','-crf','14','-pix_fmt','yuv420p',
        '-movflags','+faststart',str(path)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as ff:
        try:
            for job,folder,r in pairs:
                t=r['t']
                image=np.full((400,1280,3),[42,29,21],np.uint8)
                for j,k in enumerate(('before','hud')):
                    image[40:,j*640:(j+1)*640]=cv2.imread(str(folder/f'{t}-{yaw}-{k}.png'))
                plan=r['plan']
                end=plan['action']['trajectory'][-1][1]
                for x,label in [(12,f'Before  /  {job}   f{t:02}'),(652,f"3D + HUD     {r['speed']:.1f} m/s     plan {end:.1f} m    brake {plan['controls']['brake']:.2f}")]:
                    cv2.putText(image,label,(x,26),cv2.FONT_HERSHEY_SIMPLEX,.57,(235,237,222),1,cv2.LINE_AA)
                ff.stdin.write(image.tobytes())
        finally:ff.stdin.close()
        assert ff.wait()==0
    verify=cv2.VideoCapture(str(path))
    count=0
    while True:
        ok,im=verify.read()
        if not ok:break
        assert im.shape==(400,1280,3)
        count+=1
    verify.release()
    assert count==len(pairs)
if __name__=='__main__':score(OUT/'loop'/sys.argv[1])
