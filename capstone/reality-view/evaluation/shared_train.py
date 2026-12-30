"""Train only the new view decoder from subsequent sensor packets."""
from shared_model import *
from shared_data import split,TRAIN,VAL,TIMES,LIGHTS,digest,input_digest
import json,time,random

@torch.no_grad()
def record(encoder,clip,t,lighting,rng):
    state=encoder.encode(clip,t,lighting)
    target=images(clip,t+1,lighting)
    pts=cuda(clip.points(t+1)[:,:3])
    R,o=motion(clip,t,t+1)
    pts[:,:2]=pts[:,:2]@R.T+o
    blocks=[]
    for j in range(6):
        q=sensor_query(clip,t,j)
        x,_,dyn=features(state,q)
        _,idx,z=project(pts,q)
        depth=z.new_full((288*480,),torch.inf)
        depth.scatter_reduce_(0,idx,z,'amin')
        valid=depth.isfinite().reshape(288,480)
        depth=depth.reshape(288,480)
        y=torch.cat([x,target[j].permute(2,0,1),valid[None],(1/(1+depth/10))[None]])
        # Equal-sized crops centred on each projected road user and random context.
        n,_,stats,centres=cv2.connectedComponentsWithStats(dyn.byte().cpu().numpy())
        coords=[c for c,k in zip(centres[1:],stats[1:]) if k[4]>=25][:4]
        coords.extend((rng.integers(32,448),rng.integers(32,256)) for _ in range(5))
        for u,v in coords:
            a,b=np.clip(int(u)-40,0,400),np.clip(int(v)-40,0,208)
            blocks.append(y[:,b:b+80,a:a+80])
    return torch.stack(blocks).half().cpu()

def losses(net,y,augment):
    x,rgb,valid,z=y[:,:32].clone(),y[:,32:35],y[:,35:36],y[:,36:37]
    dynamic=x[:,18:19].clone()
    if augment:
        holes=F.interpolate((torch.rand(len(x),1,10,10,device=x.device)>.16).float(),scale_factor=8)
        x[:,3:6]*=holes
        x[:,12:14]*=holes
        x[:,15+1:20]*=holes
        x[:,16:17]+=1-holes
    pred,depth=net(x)
    def mean(a,m): return (a*m).sum()/m.sum().clamp_min(1)
    rgb_err=(pred-rgb).abs().mean(1,keepdim=True)
    rgb_loss=mean(rgb_err,1+3*dynamic)
    edge=(pred.diff(dim=3)-rgb.diff(dim=3)).abs().mean()+(pred.diff(dim=2)-rgb.diff(dim=2)).abs().mean()
    lidar=mean((depth-z).abs(),valid)
    # Per-actor crop normalisation prevents a large car dominating small users.
    support=valid*dynamic
    per=support.sum((1,2,3))
    obj=mean(((depth-z).abs()*support).sum((1,2,3))/per.clamp_min(1),(per>0).float())
    return torch.stack([rgb_loss,edge,lidar,obj])

def score(net,data):
    with torch.no_grad():
        return torch.stack([losses(net,x.float(),False) for x in data.split(48)]).mean(0)

def train(steps=1100):
    torch.manual_seed(642)
    rng=np.random.default_rng(642)
    dirs=split()
    inputs={i:input_digest(dirs[i],True) for i in TRAIN+VAL}
    enc=Backbone()
    data={}
    stats={}
    for k,ids in [('train',TRAIN),('val',VAL)]:
        parts=[]
        for i in ids:
            c=Clip(dirs[i])
            for light in LIGHTS:
                for t in TIMES:
                    v=record(enc,c,t,light,rng)
                    if v.shape[1:]!=(37,80,80) or not v.isfinite().all() or v[:,35].sum()==0:
                        raise ValueError((i,light,t))
                    parts.append(v)
            print(k,i,len(parts),flush=True)
        data[k]=torch.cat(parts).cuda()
        v=data[k]
        stats[k]=dict(crops=len(v),depth_samples=int(v[:,35].sum(dtype=torch.float32)),
            dynamic_samples=int((v[:,35]*v[:,18]).sum(dtype=torch.float32)))
        assert stats[k]['dynamic_samples']>0
    del enc
    net=RV().to('cuda',memory_format=torch.channels_last)
    print(stats,flush=True)
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00015)
    weights=cuda([1,.35,.12,.12])
    best=float('inf')
    log=[]
    start=time.perf_counter()
    for step in range(steps+1):
        if step:
            batch=data['train'][torch.randint(len(data['train']),(24,),device='cuda')].float()
            opt.zero_grad(set_to_none=True)
            loss=losses(net,batch.contiguous(memory_format=torch.channels_last),True)@weights
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2,error_if_nonfinite=True)
            opt.step()
            sched.step()
        if step%100==0 or step==steps:
            metrics=score(net,data['val'])
            value=float(metrics@weights)
            row=dict(step=step,val=value,components=metrics.tolist(),seconds=time.perf_counter()-start)
            log.append(row)
            print(row,flush=True)
            if step and value<best:
                best=value
                torch.save(dict(state=net.state_dict(),train=TRAIN,val=VAL,step=step,inputs=inputs,
                   encoder=digest(WEIGHT),split=digest(OUT/'split.json'),model=digest(HERE/'shared_model.py')),OUT/'rv.pt')
    (OUT/'train.json').write_text(json.dumps(dict(stats=stats,log=log,device=torch.cuda.get_device_name()),indent=2,allow_nan=False))

if __name__=='__main__': train()
