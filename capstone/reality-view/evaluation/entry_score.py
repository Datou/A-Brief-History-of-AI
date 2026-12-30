"""Score HUD-free RGB after entry_movie finishes. No reference input to the renderer."""
import argparse,json
from pathlib import Path
import cv2
import numpy as np
from shared_data import OUT
from compare_fv import ribbon,ImageFont

def read(p):
    v=cv2.imread(str(p))
    if v is None or v.shape!=(360,640,3):raise ValueError(str(p))
    return v

def score(d,font):
    data=json.loads((d/'path.json').read_text())
    target=d/'environment'
    rows=[]
    fonts=[ImageFont.truetype(str(font),n) for n in (18,16)]
    for r in data:
        stem=f"{r['t']:03d}"
        if not (d/f'{stem}-rgb.png').exists():continue
        truth=read(d/f'{stem}-rgb.png')
        label=read(d/f'{stem}-mask.png')[:,:,2]
        gt=truth.astype(np.float32)
        imgs=[read(d/m/f'{stem}-raw.png') for m in ['shared','environment']]
        err=[np.abs(im-gt).mean(2)/255. for im in imgs]
        results={}
        for name,m in [('full',label>=0),('background',label==0),('cars',label==1)]:
            results[name]=[int(m.sum()),*[float(e[m].sum(dtype=np.float64)) for e in err]]
        rows.append(dict(frame=r['t'],pitch=r['pitch'],**results))
        title=f"F{stem}     /     {r['pitch']:.0f}°"
        bars=[ribbon(k,title,color,fonts) for k,color in [('RV  /  原版','#AEC1D0'),('RV  /  多帧融合','#8EC8FF'),('仿真真值','#87E4D4')]]
        grid=np.vstack([bars[0],imgs[0],bars[1],imgs[1],bars[2],truth])
        assert cv2.imwrite(str(target/f'{stem}-compare.png'),grid)
    result={}
    for tag,group in [('all',rows),('overhead',[r for r in rows if r['pitch']>89.99]),('approach',[r for r in rows if r['pitch']<11])]:
        out={'views':len(group)}
        for key in ['full','background','cars']:
            n,before,after=np.sum([r[key] for r in group],0)
            out[key]=dict(before=before/n,after=after/n,relative_drop=1-after/before)
        result[tag]=out
    print(json.dumps(result,indent=2))
    (target/'scores.json').write_text(json.dumps(dict(summary=result,rows=rows),indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--name',default='garden1')
    ap.add_argument('--font',type=Path,default=Path('C:/Windows/Fonts/msyh.ttc'))
    a=ap.parse_args()
    score(OUT/'aisle'/a.name,a.font)

