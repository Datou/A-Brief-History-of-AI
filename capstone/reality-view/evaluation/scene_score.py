"""Score every fixed query, including occlusions, then report the legacy clear-view gate."""
import json
from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from scene_reference import OUT,BLIND,TEST_FRAMES,TEST_YAWS,check
from geometry640_sensors import orbit_camera
from geometry640_score import counts,scores
from gap_audit import target,read
from reconstruction_gate import evaluate

def metrics(img,gt,k,z,pred,yaw):
    assert img.shape==gt.shape==(360,640,3)
    assert pred['owner'].shape==pred['depth'].shape==(360,640)
    s=scores(counts(img,gt,k,z,pred))
    P,K,_=orbit_camera(yaw)
    high=(k==7)&(P[2,3]+z*(P[2,2]+P[2,1]*(np.arange(360)[:,None]+.5-180)/K[1,1])>4.5)
    if high.any():
        s['high_hit']=float((abs(z-pred['depth'])<=.1+.02*z)[high].mean())
    s['ground_rgb']=float(cv2.absdiff(img,gt)[k==1].mean()/255) if (k==1).any() else None
    return s


def summary(rows):
    def mean(key,field):
        a=[r[key][field] for r in rows if r[key].get(field) is not None]
        return float(np.mean(a)) if a else None
    return {k:{f:mean(k,f) for f in ['rgb','ground_rgb','iou','depth','building_depth']} for k in ('student','teacher')}


def compare(folder,row):
    sheet=Image.new('RGB',(640,1188),'#101b27')
    draw=ImageDraw.Draw(sheet)
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',16)
    for i,(k,label) in enumerate([('student','SceneStudent'),('teacher','geometry640'),('truth','仿真真值')]):
        origin=i*396
        draw.text((12,origin+6),label,font=font,fill='#92e8cf' if i==0 else 'white')
        caption=f"{row['clip']}   f{int(row['frame'])}   {row['yaw']:+d}°"
        if i!=2:
            caption+=f"    L1 {row[k]['rgb']:.4f}"
        draw.text((628,origin+18),caption,anchor='rm',font=font,fill='#c9d7e4')
        sheet.paste(Image.open(OUT/row['paths'][k]),(0,origin+36))
    sheet.save(folder/(row['key']+'.png'))


def main():
    check()
    out=OUT/'review'
    out.mkdir(exist_ok=True)
    rows=json.loads((OUT/'reference/visibility.json').read_text())
    assert {(r['clip'],int(r['frame']),r['yaw']) for r in rows}=={
        (n,t,y) for n in BLIND for t in TEST_FRAMES for y in TEST_YAWS}
    assert len(rows)==27
    for r in rows:
        n,f,y=r['clip'],r['frame'],r['yaw']
        key=f'{n}-f{int(f)}-yaw{y}'
        ref=OUT/'reference'/n/str(y)
        gt,k,z=target(ref,f)
        r.update(key=key,paths={'truth':(ref/('truth-'+f+'.png')).relative_to(OUT).as_posix()})
        for label,folder in [('student',OUT/'blind'/key),('teacher',OUT/'geometry640/test'/key)]:
            file=folder/(label+'.png')
            r['paths'][label]=file.relative_to(OUT).as_posix()
            with np.load(file.with_suffix('.npz')) as pred:
                r[label]=metrics(read(file),gt,k,z,pred,y)
        r['student_teacher_l1']=float(cv2.absdiff(read(OUT/r['paths']['student']),read(OUT/r['paths']['teacher'])).mean()/255)
        compare(out,r)
    clear=[r for r in rows if r['clear']]
    stats=dict(all=summary(rows),clear=summary(clear),total=len(rows),accepted=len(clear),
               student_teacher_l1=float(np.mean([r['student_teacher_l1'] for r in rows])),
               per_clip={n:summary([r for r in rows if r['clip']==n]) for n in BLIND})
    for label in ('student','teacher'):
        records=[dict(clip=r['clip'],frame=r['frame'],yaw=r['yaw'],occluded=r['occluded'],
                      accepted=r['clear'],truth=r['paths']['truth'],metrics={'reconstructed':r[label]}) for r in rows]
        path=OUT/(label+'_metrics.json')
        path.write_text(json.dumps(dict(records=records),indent=2))
        gate=evaluate(path,views_per_clip=9,high_hit_min=.70)
        (OUT/(label+'_gate.json')).write_text(json.dumps(gate,indent=2))
        stats[label+'_gate']={k:gate[k] for k in ['passed','view_pass_rate','sampled','clip_pass_rates']}
        stats[label+'_gate']['passed_views']=sum(r['passed'] for r in gate['records'])
    src=[]
    for n in BLIND:
        for t in TEST_FRAMES:
            for j in range(6):
                orig=OUT/'logs'/n/'images'/f'{t:05d}_c{j}.jpg'
                rebuilt=OUT/'audit'/n/'0'/f'source-{t:05d}-c{j}.jpg'
                src.append(float(cv2.absdiff(read(orig),read(rebuilt)).mean()/255))
    stats['source_replay']=dict(images=len(src),mean=float(np.mean(src)),max=max(src))
    (OUT/'summary.json').write_text(json.dumps(dict(summary=stats,rows=rows),indent=2,allow_nan=False))
    print(json.dumps(stats,indent=2))
    page=Path(__file__).with_name('scene_gallery.html').read_text(encoding='utf8')
    (OUT/'index.html').write_text(page.replace('__DATA__',json.dumps(rows)),encoding='utf8')


if __name__=='__main__':
    main()
