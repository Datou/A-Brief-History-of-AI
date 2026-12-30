"""Replay warm timing, including readback, excluding simulator and PNG encoding."""
from parking_run import *

@torch.inference_mode()
def bench(folder,paced=False):
    net=decoder()
    rows=[]
    for task,sign in [('forward',1),('reverse',-1)]:
        d=folder/task
        clip=Clip(d)
        enc,policy=StreamEncoder(),Parking(sign)
        for t in range(4,clip.n):
            torch.cuda.synchronize()
            if paced and t>=8:
                if t==8:epoch=time.perf_counter()
                due=epoch+.2*(t-8)
                time.sleep(max(0,due-time.perf_counter()))
            start=time.perf_counter()
            state=enc.encode(clip,t,'day')
            phase,cmd,path=policy.step(state,clip.idx['frames'][t])
            torch.cuda.synchronize()
            mid=time.perf_counter()
            camera=auto_camera(policy,t)
            raw,hud=parking_view(state,net,camera,policy,path)
            image=hud.cpu().numpy()
            end=time.perf_counter()
            if t>=8:
                arrival=due if paced else start
                rows.append([(mid-start)*1000,(end-mid)*1000,(end-start)*1000,
                             (mid-arrival)*1000,(end-arrival)*1000])
            if t==clip.n-1 and not paced:
                cv2.imwrite(str(d/'replay.png'),image[:,:,::-1])
    data=np.array(rows)
    result=dict(frames=len(rows),p50_p95_ms={k:np.percentile(col,[50,95]).tolist()
                     for k,col in zip(['drive','rv','total','drive_from_arrival','display_from_arrival'],data.T)},
                     within_200ms=int((data[:,4]<=200).sum()),drive_within_200ms=int((data[:,3]<=200).sum()))
    print(result)
    dump(folder/('paced.json' if paced else 'bench.json'),result)
if __name__=='__main__':
    import sys
    bench(BASE/sys.argv[1],'--paced' in sys.argv)
