"""Causal cache equivalence and paired warm timing on full consecutive sensor packets."""
import argparse,json
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
from shared_eval import torch,clock,Clip,Backbone,dump,OUT
from shared_live import decoder
from shared_stream import StreamEncoder,SurfaceScene,LAGS
from shared_fast import rig
from stream_eval import ROOT,IDS,directory,locked

@torch.inference_mode()
def run(exact=False):
    if exact:
        # CUDA median may pick different indices on ties. Only its value is used.
        torch.use_deterministic_algorithms(True,warn_only=True)
    locked()
    cache=StreamEncoder()
    full=Backbone()
    net=decoder()
    stats=[]
    for i in IDS:
        clip=Clip(directory(i))
        full.encode(clip,6,'day')
        # Fill both parities for t-4 and t-2. No unreported future prefetch.
        for t in (6,7): cache.encode(clip,t,'day')
        assert len(cache.cache)<=max(LAGS)+1
        for t in range(8,32):
            yaw=19 if t<20 else 98
            rig(yaw)
            start=clock()
            prev=cache.misses
            s=cache.encode(clip,t,'day')
            m=clock()
            assert cache.misses==prev+1 and set(cache.cache)==set(range(t-4,t+1))
            scene=SurfaceScene(s,net)
            q=clock()
            a,b,n=scene.render(yaw)
            b.cpu()
            end=clock()
            ref=full.encode(clip,t,'day')
            finish=clock()
            cells=int((ref['drive']!=s['drive']).sum())
            shared=float((ref['shared']-s['shared']).abs().max())
            matches=torch.equal(ref['points'],s['points'])
            if exact and (not matches or shared or cells):
                raise RuntimeError(f'Cache mismatch {i} {t}')
            stats.append(dict(seed=i,t=t,yaw=yaw,cached=m-start,direct=finish-end,
                prepare=q-m,query=end-q,total=end-start,hidden=n,shared_error=shared,drive_changed=cells,points_equal=matches))
        print('sequence',i,'hits',cache.hits,'misses',cache.misses,flush=True)
        cache.encode(clip,12,'day')
        assert cache.misses==3 and cache.hits==0 and max(cache.cache)==12
    # Validate isolation on a lighting switch on a packet with identical geometry.
    d=Clip(OUT.parent/'sensor-v4/logs/blind-318503-town')
    first=cache.encode(d,18,'day')
    second=cache.encode(d,18,'night')
    assert cache.misses==3 and cache.hits==0 and not torch.equal(first['pano'],second['pano'])
    assert torch.equal(second['drive'],full.encode(d,18,'night')['drive'])
    sizes={k:np.percentile([s[k] for s in stats],[50,95]).tolist() for k in
        ['cached','direct','prepare','query','total','shared_error']}
    print('Changed cells',sum(s['drive_changed'] for s in stats),'point differences',sum(not s['points_equal'] for s in stats))
    dump(ROOT/('exact.json' if exact else 'speed.json'),dict(p50_p95=sizes,rows=stats))
    print(json.dumps(sizes))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--exact',action='store_true')
    run(ap.parse_args().exact)

