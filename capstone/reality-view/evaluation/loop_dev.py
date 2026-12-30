from loop_run import *
from loop_cars import VehicleLayer
from gap_audit import read
@torch.inference_mode()
def run():
    d=BASE/'dev1/yield'
    c=Clip(d)
    enc=StreamEncoder()
    net=decoder()
    agg=[]
    for t in STAMPS:
        s=enc.encode(c,t,'day')
        scene=DriveView(s,net)
        cars=VehicleLayer(s)
        print(t,[(np.round(r['xy'],1).tolist(),np.round(r['size'],1).tolist()) for r in cars.summary])
        for a in (-33,17,57):
            layers=scene.reconstruct(a,cut=False)
            img=cars.draw(layers,a)[0].cpu().numpy()
            stem=f'{t}-{a}'
            cv2.imwrite(str(d/f'{stem}-dev.png'),img[:,:,::-1])
            gt=read(d/f'{stem}-rgb.png').astype(float)
            mask=read(d/f'{stem}-mask.png')[:,:,0]==1
            change=np.any(img!=layers[0].cpu().numpy(),2)
            agg.append([mask.sum(),change.sum(),(mask&change).sum(),*[np.abs(gt[mask]-x[mask]).mean(1).sum()/255 for x in (layers[0].cpu().numpy(),img)]])
    print(np.sum(agg,0))
if __name__=='__main__':run()
