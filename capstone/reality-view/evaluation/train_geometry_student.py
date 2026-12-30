"""Train a small causal student to imitate the geometry640 teacher."""
import argparse, json, math, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class GeometryStudent(nn.Module):
    def __init__(self, classes=10):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(23, 48, 3, stride=2, padding=1), nn.GroupNorm(8, 48), nn.SiLU(),
            nn.Conv2d(48, 80, 3, stride=2, padding=1), nn.GroupNorm(8, 80), nn.SiLU(),
            nn.Conv2d(80, 128, 3, stride=2, padding=1), nn.GroupNorm(8, 128), nn.SiLU(),
            nn.Conv2d(128, 160, 3, padding=1), nn.GroupNorm(8, 160), nn.SiLU())
        self.dec = nn.Sequential(
            nn.Conv2d(160, 128, 3, padding=1), nn.SiLU(),
            nn.Conv2d(128, 96, 3, padding=1), nn.SiLU(),
            nn.Conv2d(96, 64, 3, padding=1), nn.SiLU())
        self.rgb = nn.Conv2d(64, 3, 1)
        self.depth = nn.Conv2d(64, 1, 1)
        self.owner = nn.Conv2d(64, classes, 1)
        self.confidence = nn.Conv2d(64, 1, 1)

    def forward(self, rgb, lidar, can, yaw):
        b = rgb.shape[0]
        rgb = rgb.reshape(b, 18, rgb.shape[-2], rgb.shape[-1])
        lidar = F.interpolate(lidar, size=rgb.shape[-2:], mode='bilinear', align_corners=False)
        context = torch.cat([can, yaw], 1)[:, :, None, None].expand(-1, -1, rgb.shape[-2], rgb.shape[-1])
        x = self.enc(torch.cat([rgb, lidar, context], 1))
        x = F.interpolate(x, size=(180, 320), mode='bilinear', align_corners=False)
        x = self.dec(x)
        return dict(rgb=self.rgb(x).sigmoid(), depth=self.depth(x).sigmoid(),
                    owner=self.owner(x), confidence=self.confidence(x).sigmoid())


def load_records(root, split):
    idx = json.loads((Path(root) / 'index.json').read_text())
    return [torch.load(Path(root) / r['file'], map_location='cpu', weights_only=False) for r in idx[split]]


def batch(records, indices, device):
    rows = [records[int(i)] for i in indices]
    return (torch.stack([r['rgb'] for r in rows]).to(device),
            torch.stack([r['lidar'] for r in rows]).to(device),
            torch.stack([r['can'] for r in rows]).to(device),
            torch.stack([r['yaw'] for r in rows]).to(device),
            torch.stack([r['target_rgb'] for r in rows]).to(device),
            torch.stack([r['target_depth'] for r in rows]).to(device),
            torch.stack([r['target_owner'] for r in rows]).to(device),
            torch.stack([r['confidence'] for r in rows]).to(device))


@torch.no_grad()
def evaluate(model, records, device):
    model.eval(); rgb_err=[]; depth_err=[]; owner_acc=[]
    for start in range(0, len(records), 4):
        x=batch(records, range(start,min(start+4,len(records))), device)
        out=model(*x[:4]); target_rgb,target_depth,target_owner,conf=x[4:]
        rgb_err.append(float((out['rgb']-target_rgb).abs().mean()))
        depth_err.append(float(((out['depth']-target_depth).abs()*conf[:,None]).sum() / conf.sum().clamp_min(1)))
        owner_acc.append(float((out['owner'].argmax(1)==target_owner).float().mean()))
    model.train()
    return dict(rgb=float(np.mean(rgb_err)), depth=float(np.mean(depth_err)), owner=float(np.mean(owner_acc)))


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--cache',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True); ap.add_argument('--gate',type=Path,required=True)
    ap.add_argument('--steps',type=int,default=800); ap.add_argument('--seed',type=int,default=20261229)
    a=ap.parse_args(); gate=json.loads(a.gate.read_text())
    if not gate.get('passed',False): raise RuntimeError('geometry gate did not pass')
    torch.manual_seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(4)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train=load_records(a.cache,'train'); val=load_records(a.cache,'validation')
    model=GeometryStudent().to(device); opt=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.steps,eta_min=2e-5)
    a.out.mkdir(parents=True,exist_ok=True); best=None; t0=time.time(); log=[]
    for step in range(a.steps):
        ix=np.random.randint(0,len(train),size=4); x=batch(train,ix,device); out=model(*x[:4]); trgb,tdepth,towner,conf=x[4:]
        conf_map=conf[:,None]
        rgb=((out['rgb']-trgb).abs()*(.35+.65*conf_map)).mean()
        depth=((out['depth']-tdepth).abs()*conf_map).sum()/conf_map.sum().clamp_min(1)
        ce=F.cross_entropy(out['owner'],towner,reduction='none'); owner_weight=(.2+.8*conf)
        owner=(ce*owner_weight).mean()
        conf_loss=F.smooth_l1_loss(out['confidence'],conf_map)
        loss=rgb+.5*depth+.25*owner+.1*conf_loss
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step();sched.step()
        if (step+1)%50==0 or step==0:
            ev=evaluate(model,val,device); row=dict(step=step+1,loss=float(loss.detach()),train_rgb=float(rgb.detach()),val=ev,sec=time.time()-t0);log.append(row)
            print(row,flush=True)
            ck=dict(step=step+1,model=model.state_dict(),config=dict(parameters=sum(p.numel() for p in model.parameters()),seed=a.seed),eval=ev,gate=str(a.gate))
            torch.save(ck,a.out/'latest.pt')
            if best is None or ev['rgb']<best:
                best=ev['rgb'];torch.save(ck,a.out/'best.pt');(a.out/'best.json').write_text(json.dumps(row,indent=2))
    (a.out/'train_log.json').write_text(json.dumps(log,indent=2));print('DONE best',best)


if __name__=='__main__': main()
