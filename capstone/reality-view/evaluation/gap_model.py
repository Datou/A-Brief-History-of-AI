"""Train a small masked RGB residual on native-resolution patches, CPU or CUDA."""
import json
import argparse
import numpy as np
import torch
from torch import nn
import cv2
from gap_audit import DEV,EXP,ROOT,read,NAMES


def inputs(folder,label):
    img=read(folder/(label+'.png')).astype('f')/255
    with np.load(folder/(label+'.npz')) as data:
        z,owner=data['depth'],data['owner']
    residual=img-cv2.GaussianBlur(img,(9,9),1.7)
    depth=(8/np.maximum(z,4)).clip(0,1.5)
    flat=(owner==1).astype('f')
    cap=(owner==8).astype('f')
    surface=(owner==7).astype('f')
    # Preserve vehicles, poles and sky bit-for-bit. A small local network
    # cannot recover their geometry safely from pixel statistics.
    allow=flat+cap+surface
    return np.dstack([img,residual,depth,flat,cap,surface,allow]).astype('f')


class Repair(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(10,20,3,padding=1),nn.SiLU(),
                               nn.Conv2d(20,20,3,padding=1),nn.SiLU(),
                               nn.Conv2d(20,20,3,dilation=2,padding=2),nn.SiLU(),
                               nn.Conv2d(20,16,3,padding=1),nn.SiLU(),
                               nn.Conv2d(16,3,1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,x):
        delta=.24*torch.tanh(self.net(x[:,:10]))
        return (x[:,:3]+x[:,10:11]*delta).clamp(0,1)


def examples():
    rows=json.loads((DEV/'metrics.json').read_text())['records']
    for r in rows:
        if r['accepted']:
            yield r['path'],ROOT/'results'/r['path'],'filled',DEV/r['truth']
    for r in json.loads((EXP/'reference/visibility.json').read_text()):
        if not r['clear'] or not r['full'] or r['occluded']>.01:
            continue
        name=r['clip']
        key=f"{name}-f{int(r['frame'])}-yaw{r['yaw']}"
        d=EXP/'poles'/key
        if (d/'reconstructed.npz').exists():
            yield key,d,'reconstructed',EXP/'reference'/name/str(r['yaw'])/f"truth-{r['frame']}.png"


def train(steps):
    torch.manual_seed(122729)
    rng=np.random.default_rng(122729)
    model=Repair().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00012)
    patches=[]
    weights=[]
    keys=[]
    for key,path,label,truth in examples():
        assert not any(n in key for n in NAMES)
        x=inputs(path,label)
        y=read(truth).astype('f')/255
        a=np.dstack([x,y])
        keys.append(key)
        for j in [0,44,88,132,176,220,264,312]:
            for i in range(0,593,46):
                patch=a[j:j+48,i:i+48]
                diff=abs(patch[:,:,:3]-patch[:,:,-3:]).mean(2)*patch[:,:,10]
                patches.append(patch)
                weights.append(.035+min(.24,diff.mean()))
    weights=np.array(weights)/np.sum(weights)
    print('Training images',len(keys),'patches',len(patches),flush=True)
    losses=[]
    for step in range(steps):
        indices=rng.choice(len(patches),10,p=weights)
        v=torch.from_numpy(np.stack([patches[i] for i in indices])).permute(0,3,1,2)
        if step%2:
            v=v.flip(-1)
        x,y=v[:,:11],v[:,11:]
        out=model(x)
        diff=(out-y).abs()
        regret=(diff-(x[:,:3]-y).abs()).relu()
        grad=sum((out.diff(dim=d)-y.diff(dim=d)).abs().mean() for d in [2,3])
        loss=diff.mean()+.25*regret.mean()+.2*grad
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        losses.append(float(loss.detach()))
        if (step+1)%100==0:
            print(step+1,round(np.mean(losses[-100:]),6),flush=True)
    torch.save(dict(weights=model.state_dict(),step=steps,train=keys),ROOT/'repair.pt')
    (ROOT/'train.json').write_text(json.dumps(dict(steps=steps,keys=keys,loss=losses,seed=122729)))


@torch.inference_mode()
def infer(dev):
    ck=torch.load(ROOT/'repair.pt',map_location='cpu',weights_only=True)
    model=Repair().eval().to(memory_format=torch.channels_last)
    model.load_state_dict(ck['weights'])
    folders=sorted((ROOT/'results').glob('novel-*' if dev else 'gap-*'))
    for d in folders:
        x=torch.from_numpy(inputs(d,'filled')).permute(2,0,1)[None]
        out=model(x)[0].permute(1,2,0).numpy()
        img=np.round(out*255).astype('uint8')
        assert cv2.imwrite(str(d/'repair.png'),img[:,:,::-1])
    print('Images',len(folders))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--train',action='store_true')
    ap.add_argument('--steps',type=int,default=1100)
    ap.add_argument('--dev',action='store_true')
    args=ap.parse_args()
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    if args.train:
        train(args.steps)
    else:
        infer(args.dev)
