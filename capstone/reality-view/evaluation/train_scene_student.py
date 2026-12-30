"""Train a causal SceneStudent to predict the complete geometry640 scene state."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class SceneStudent(nn.Module):
    def __init__(self,state_dim=588):
        super().__init__(); self.state_dim=state_dim
        self.encoder=nn.Sequential(
            nn.Conv2d(21,48,3,2,1),nn.GroupNorm(8,48),nn.SiLU(),
            nn.Conv2d(48,80,3,2,1),nn.GroupNorm(8,80),nn.SiLU(),
            nn.Conv2d(80,128,3,2,1),nn.GroupNorm(8,128),nn.SiLU(),
            nn.Conv2d(128,192,3,2,1),nn.GroupNorm(8,192),nn.SiLU())
        self.head=nn.Sequential(nn.Linear(192,256),nn.SiLU(),nn.Linear(256,state_dim))

    def forward(self,rgb,lidar,can):
        b=rgb.shape[0]; rgb=rgb.reshape(b,18,rgb.shape[-2],rgb.shape[-1]); lidar=F.interpolate(lidar,size=rgb.shape[-2:],mode='bilinear',align_corners=False)
        context=can[:,:,None,None].expand(-1,-1,rgb.shape[-2],rgb.shape[-1]); x=self.encoder(torch.cat([rgb,lidar,context],1)).mean((-2,-1)); return self.head(x)


def load(root,split):
    idx=json.loads((Path(root)/'index.json').read_text()); return [torch.load(Path(root)/r['file'],map_location='cpu',weights_only=False) for r in idx[split]]


def batch(rows,device):
    return [torch.stack([r[k] for r in rows]).to(device) for k in ('rgb','lidar','can','scene')]


@torch.no_grad()
def evaluate(model,rows,device):
    model.eval(); l=[]; active=[]; body=[]; roof=[]; building=[]
    for i in range(0,len(rows),4):
        x=batch(rows[i:i+4],device); p=model(*x[:3]); y=x[3]; l.append(float((p-y).abs().mean())); bits=torch.cat([y[:,0:252:21],y[:,252:444:16],y[:,444::12]],1); pred_bits=torch.cat([p[:,0:252:21],p[:,252:444:16],p[:,444::12]],1); active.append(float(((pred_bits>0.5)==(bits>0.5)).float().mean())); body.append(float((p[:,:252]-y[:,:252]).abs().mean())); roof.append(float((p[:,252:444]-y[:,252:444]).abs().mean())); building.append(float((p[:,444:]-y[:,444:]).abs().mean()))
    model.train(); return dict(state_l1=float(np.mean(l)),active_acc=float(np.mean(active)),body_l1=float(np.mean(body)),roof_l1=float(np.mean(roof)),building_l1=float(np.mean(building)))


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--cache',type=Path,required=True); ap.add_argument('--out',type=Path,required=True); ap.add_argument('--steps',type=int,default=1200); ap.add_argument('--seed',type=int,default=20261229); a=ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(4); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    idx=json.loads((a.cache/'index.json').read_text()); model=SceneStudent(int(idx['state_dim'])).to(device); train=load(a.cache,'train'); val=load(a.cache,'validation'); opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01); sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.steps,eta_min=2e-5)
    a.out.mkdir(parents=True,exist_ok=True); best=None; log=[]; start=time.perf_counter()
    for step in range(a.steps):
        rows=[train[np.random.randint(len(train))] for _ in range(min(4,len(train)))]; x=batch(rows,device); pred=model(*x[:3]); target=x[3]
        # Presence bits are more important than the long continuous parameter tail.
        active=torch.zeros_like(target); active[:,::21]=1; active[:,252::16]=1; active[:,444::12]=1
        weight=1+.5*active; loss=((pred-target).abs()*weight).mean(); opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),2.); opt.step(); sched.step()
        if (step+1)%50==0 or step==0:
            ev=evaluate(model,val,device); row=dict(step=step+1,loss=float(loss.detach()),val=ev,sec=time.perf_counter()-start); print(row,flush=True); log.append(row); ck=dict(step=step+1,model=model.state_dict(),config=dict(state_dim=idx['state_dim'],parameters=sum(p.numel() for p in model.parameters()),seed=a.seed)); torch.save(ck,a.out/'latest.pt')
            if best is None or ev['state_l1']<best: best=ev['state_l1']; torch.save(ck,a.out/'best.pt'); (a.out/'best.json').write_text(json.dumps(row,indent=2))
    (a.out/'train_log.json').write_text(json.dumps(log,indent=2)); print('DONE',best,device)


if __name__=='__main__':main()
