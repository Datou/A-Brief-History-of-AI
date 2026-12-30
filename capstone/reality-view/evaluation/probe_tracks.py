from shared_stream import StreamEncoder
from shared_model import OUT,Clip
from vehicle_packets import packet
from vehicle3d import Tracker
import numpy as np
enc=StreamEncoder()
for name in ['aisle/holdout2/right','loop/holdout2/restart']:
    clip=Clip(OUT/name)
    tracker=Tracker()
    for t in range(4,clip.n):
        f=clip.idx['frames'][t]
        state=enc.encode(clip,t,'day')
        p=packet(state)
        tracks=tracker.step(f['t'],f['can']['speed'],f['can']['yawRate'],p)
        if t in (5,20,30,40,50,55,68,80):
            print(name,t,len(tracks),flush=True)
            for tr in tracks:print(tr['id'],np.round(tr['xy'],1),np.round(tr['axis'],2),np.round(tr['size'],1),np.round(tr['velocity'],1),tr['misses'],flush=True)

