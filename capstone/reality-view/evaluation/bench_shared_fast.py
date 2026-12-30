"""Measure both implementations on the same states. Check 8-bit render drift."""
import json
from shared_layer_test import signature,plan,FOLDER
from shared_layers import layers,object_bounds,clock,verify,OUT,torch,Clip,Backbone,RV,np,dump,digest,HERE
from shared_fast import FastScene,rig

@torch.inference_mode()
def bench():
    verify()
    manifest=json.loads((FOLDER/'lock.json').read_text())
    assert manifest['signature']==signature()
    net=RV().cuda().eval().to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load(OUT/'rv.pt',weights_only=True)['state'])
    enc=Backbone()
    stats=[]
    for d,root,yaws in plan():
        clip=Clip(d)
        for t in (18,36,55,71):
            start=clock()
            state=enc.encode(clip,t,'day')
            mid=clock()
            encode=mid-start
            fast=FastScene(state,net)
            end=clock()
            backup=state['drive'].clone()
            bounds=object_bounds(state)
            for yaw in yaws: rig(yaw)
            for yaw in yaws:
                start=clock()
                before,after,count=fast.render(yaw)
                b,a=before.cpu().numpy(),after.cpu().numpy()
                runtime=clock()-start
                start=clock()
                b0,a0,n=layers(state,net,yaw,bounds)
                reference=clock()-start
                assert n==count and torch.equal(state['drive'],backup)
                diff=np.maximum(np.abs(a0.astype(float)-a),np.abs(b0.astype(float)-b))
                if diff.max()>1 or diff.mean()>.01: raise ValueError((root.name,t,yaw,diff.max(),diff.mean()))
                stats.append(dict(name=root.name,t=t,yaw=yaw,cut=bool(n),max_delta=float(diff.max()),
                    mean_delta=float(diff.mean()),encode_ms=encode,
                    prepare_ms=end-mid,query_ms=runtime,original_ms=reference))
        print(root.name,len(stats),flush=True)
    result={}
    for name,items in [('all',stats),('cut',[s for s in stats if s['cut']]),('clear',[s for s in stats if not s['cut']])]:
        result[name]={k:np.percentile([s[k] for s in items],[50,95]).tolist()
            for k in ('encode_ms','prepare_ms','query_ms','original_ms')}
    print(result,flush=True)
    dump(FOLDER/'speed.json',dict(summary=result,rows=stats,runtime=digest(HERE/'shared_fast.py')))

if __name__=='__main__': bench()
