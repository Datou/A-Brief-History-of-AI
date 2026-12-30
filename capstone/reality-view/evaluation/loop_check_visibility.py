from loop_second import *
from loop_visibility import VisibleLayer as VehicleLayer
from gap_audit import read

@torch.inference_mode()
def test():
    enc,net=StreamEncoder(),decoder()
    allrows=[]
    for _,_,task in JOBS:
        d=BASE/'holdout2'/task
        c=Clip(d)
        scores=[]
        for t in STAMPS:
            s=enc.encode(c,t,'day')
            scene=DriveView(s,net)
            cars=VehicleLayer(s)
            for a in YAWS:
                layers=scene.reconstruct(a,cut=False)
                img=cars.draw(layers,a)[0].cpu().numpy()
                stem=f'{t}-{a}'
                gt=read(d/f'{stem}-rgb.png').astype(float)
                mask=read(d/f'{stem}-mask.png')[:,:,0]==1
                rim=cv2.morphologyEx(mask.astype('uint8'),cv2.MORPH_GRADIENT,np.ones((5,5),np.uint8))>0
                scores.append([np.abs(gt[m]-x[m]).sum()/765 for m in (mask,rim) for x in (layers[0].cpu().numpy(),img)])
                if a==6:cv2.imwrite(str(d/f'{stem}-recheck.png'),img[:,:,::-1])
        print(task,np.sum(scores,0),flush=True)
        allrows.extend(scores)
    print('paired',np.sum(allrows,0))
if __name__=='__main__':test()

