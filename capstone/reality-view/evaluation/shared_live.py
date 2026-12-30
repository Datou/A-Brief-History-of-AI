"""Query the model interactively. No access to evaluation references or simulator poses."""
import argparse
from pathlib import Path
from time import perf_counter

from shared_fast import FastScene
from shared_model import Backbone,Clip,RV,WEIGHT,HERE,OUT,torch,np,cv2
from shared_data import digest,BASE,TIMES

def decoder():
    ck=torch.load(OUT/'rv.pt',weights_only=True,map_location='cpu')
    if digest(WEIGHT)!=ck['encoder'] or digest(HERE/'shared_model.py')!=ck['model']:
        raise ValueError('Backbone or decoder does not match the checkpoint')
    net=RV().cuda().eval().to(memory_format=torch.channels_last)
    net.load_state_dict(ck['state'])
    return net

def state_for(encoder,clip,t,light,net):
    if t<4 or t>=clip.n: raise ValueError('Frame is outside the causal history')
    if light=='night' and t not in TIMES: raise ValueError(f'Night packets available at {TIMES}')
    return FastScene(encoder.encode(clip,t,light),net)

def snapshot(scene,yaw,enabled):
    before,after,_=scene.render(yaw)
    return (after if enabled else before).cpu().numpy()[:,:,::-1].copy()

def smoke(scene):
    backup=scene.state['drive'].clone()
    first=snapshot(scene,37,True)
    off=snapshot(scene,37,False)
    ms=[]
    for yaw in np.arange(-179.5,180,7.5):
        start=perf_counter()
        image=snapshot(scene,float(yaw),True)
        ms.append((perf_counter()-start)*1000)
        assert image.shape==(360,640,3) and image.dtype==np.uint8
    again=snapshot(scene,37,True)
    assert np.max(np.abs(again.astype(int)-first))<=1
    assert torch.equal(scene.state['drive'],backup)
    print('Uncached camera angles',len(ms),'p50/p95 ms',np.percentile(ms,[50,95]),
          'changed pixels at +37',np.any(first!=off,axis=2).sum())

def show(scene):
    title='RV | Drag to orbit | Space: toggle cutaway | Esc: quit'
    cv2.namedWindow(title,cv2.WINDOW_AUTOSIZE)
    yaw=37.
    anchor=None
    enabled=True
    def mouse(event,x,y,flags,param):
        nonlocal anchor,yaw
        if event==cv2.EVENT_LBUTTONDOWN: anchor=(x,yaw)
        if event==cv2.EVENT_LBUTTONUP: anchor=None
        if anchor and flags&cv2.EVENT_FLAG_LBUTTON:
            yaw=((anchor[1]+(x-anchor[0])*.5+180)%360)-180
    cv2.setMouseCallback(title,mouse)
    cv2.imshow(title,snapshot(scene,yaw,enabled))
    last=(yaw,enabled)
    try:
        while cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)>0:
            if last!=(yaw,enabled):
                last=(yaw,enabled)
                cv2.imshow(title,snapshot(scene,yaw,enabled))
            key=cv2.waitKey(8)&255
            if key in (27,ord('q')): break
            if key==32: enabled=not enabled
            if key in (ord('a'),ord('d')): yaw=((yaw+(1 if key==ord('d') else -1)+180)%360)-180
    finally:
        cv2.destroyAllWindows()

@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--clip',type=Path,default=BASE/'sensor-v4/logs/blind-318503-town')
    ap.add_argument('--frame',type=int,default=18)
    ap.add_argument('--light',choices=('day','night'),default='night')
    ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    scene=state_for(Backbone(),Clip(args.clip),args.frame,args.light,decoder())
    (smoke if args.smoke else show)(scene)

if __name__=='__main__': main()
