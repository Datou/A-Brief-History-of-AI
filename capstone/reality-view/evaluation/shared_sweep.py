"""Additional display stress test, separate from the frozen novel-view metrics."""
from shared_display import *
from shared_eval import HERE
from shared_data import replay

@torch.inference_mode()
def sweep():
    dirs,lock=verify()
    net=RV().cuda().eval().to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load(OUT/'rv.pt',weights_only=True)['state'])
    enc=Backbone()
    rows=[]
    folder=OUT/'sweep'
    folder.mkdir(exist_ok=True)
    for i in TEST:
        best=None
        for t in TIMES:
            state=enc.encode(Clip(dirs[i]),t,'day')
            drive=state['drive'].clone()
            bounds=object_bounds(state)
            for yaw in range(-165,181,15):
                x,z,dyn=features(state,orbit(yaw))
                raw=rgb(net,x)
                before,after,stats=draw(raw,x,z,yaw,bounds)
                row=dict(seed=i,t=t,yaw=yaw,**stats)
                if stats['changed']:
                    prefix=f'{i}-{t}-{yaw}'
                    for name,img in [('before',before),('after',after)]:
                        row[name]=save(folder/f'{prefix}-{name}.png',torch.from_numpy(img))[0]
                    if best is None or row['restored']>best['restored']: best=row
                rows.append(row)
            assert torch.equal(state['drive'],drive)
        print(i,sum(r['changed']>0 for r in rows if r['seed']==i),best,flush=True)
    dump(OUT/'sweep.json',dict(frozen=digest(LOCK),display=digest(HERE/'shared_display.py'),rows=rows))
    return dirs,rows

if __name__=='__main__':
    dirs,rows=sweep()
    for i in TEST:
        best=max([r for r in rows if r['seed']==i],key=lambda r:r['restored'])
        if best['restored']: replay(dirs[i],'day',best['yaw'])
