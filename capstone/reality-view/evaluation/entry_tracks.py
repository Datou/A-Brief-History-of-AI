"""Replay CAN and range packets for a vehicle visibility audit, without the RV decoder."""
import sys, torch
from entry_drive import BASE,Clip,StreamEncoder,dump
from vehicle_display import Scene
@torch.inference_mode()
def run(d):
    clip=Clip(d)
    enc=StreamEncoder()
    scene=Scene()
    rows=[]
    for t in range(4,clip.n):
        s=enc.encode(clip,t,'day')
        f=clip.idx['frames'][t]
        scene.update(s,f)
        rows.append(dict(t=t,tracks=scene.tracks))
        if t>=87:
            print(t,' '.join('%d:(%.1f,%.1f|%.1f,%.1f) %d/%d'%(r['id'],*r['xy'],*r['velocity'],r['hits'],r['misses'])for r in scene.tracks if abs(r['xy'][1])<8),flush=True)
    dump(d/'track-audit.json',rows)
if __name__=='__main__':
    run(BASE/sys.argv[1])

