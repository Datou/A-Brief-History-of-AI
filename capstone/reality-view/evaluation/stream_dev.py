from shared_stream import *
from shared_live import decoder
from shared_model import Clip,OUT,cv2,np
from shared_eval import clock
from gap_audit import read
import json

@torch.inference_mode()
def dev():
    enc=StreamEncoder()
    net=decoder()
    res=OUT/'stream-dev'
    res.mkdir(exist_ok=True)
    data=[]
    for name,clip,angles in [('ped-holdout','stress-457905-city',[31,49,64,79,124]),('ped-extra','stress-446804-city',[22,52,82,127])]:
        c=Clip(OUT/'people'/clip)
        for t in (18,36,55,71):
            s=enc.encode(c,t,'day')
            b=FastScene(s,net)
            m=SurfaceScene(s,net)
            for yaw in angles:
                raw,cut,_=b.render(yaw)
                raw2,cut2,_=m.render(yaw)
                stem=f'{name}-{t}-{yaw}'
                for key,y in [('old',raw),('new',raw2),('cut',cut2)]:
                    cv2.imwrite(str(res/f'{stem}-{key}.png'),y.cpu().numpy()[:,:,::-1])
                ref=OUT/name/str(yaw)
                gt=read(ref/f'truth-with-ego-{t:05}.png')
                k=read(ref/f'classes-{t:05}.png')[:,:,0]
                rv=OUT/'layers/reveal'
                gt2=read(rv/f'{stem}-rgb.png')
                k2=read(rv/f'{stem}-label.png')[:,:,0]
                errs=[np.abs(a.cpu().numpy().astype(float)-g).mean(2)/255 for a,g in [(raw,gt),(raw2,gt),(cut,gt2),(cut2,gt2)]]
                for group in [1,2,3,4,7,9]:
                    mask=k==group if group!=9 else k!=5
                    data.append([group,mask.sum(),*[e[mask].sum() for e in errs[:2]]])
                    if group in [2,3,4]:
                        mask=(k==7)&(k2==group)
                        data.append([group+10,mask.sum(),*[e[mask].sum() for e in errs[2:]]])
    data=np.array(data)
    for g in np.unique(data[:,0]):
        _,n,b,a=data[data[:,0]==g].sum(0)
        print(g,n,round(b/n,5),round(a/n,5),round((1-a/b)*100,2))
if __name__=='__main__':dev()
