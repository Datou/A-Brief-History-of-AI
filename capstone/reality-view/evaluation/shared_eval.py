"""Publish all predictions and integrity manifest before running the separate scorer."""
import json, time, argparse
from functools import lru_cache
from shared_data import split, input_digest, digest, TRAIN, VAL, TEST, TIMES, ANGLES, LIGHTS, OUT, HERE
from shared_model import Backbone, Clip, RV, WEIGHT, orbit, features, torch, cv2, np, F
from geometry640_profiles import Sections

LOCK=OUT/'frozen.json'

def dump(p,data):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False))
    tmp.replace(p)

def signature(dirs):
    return dict(checkpoint=digest(OUT/'rv.pt'),split=digest(OUT/'split.json'),
        encoder=digest(WEIGHT),code={p.name:digest(p) for p in
        [HERE/name for name in ('shared_data.py','shared_eval.py','shared_model.py','shared_train.py',
            'render_ego_probe.mjs','geometry640_profiles.py','geometry640_vehicles.py')] +
        [WEIGHT.parents[1]/n for n in ('bev_common.py','train-fusion.py')]},
        test={str(i):input_digest(dirs[i],False) for i in TEST})

def verify():
    dirs=split()
    lock=json.loads(LOCK.read_text())
    if lock['signature']!=signature(dirs): raise ValueError('Changed inputs, code or weights')
    expected=[(i,l,t,a) for i in TEST for l in LIGHTS for t in TIMES for a in ANGLES]
    if expected!=[(r['seed'],r['light'],r['t'],r['yaw']) for r in lock['rows']]:
        raise ValueError('Incomplete or duplicate predictions')
    for r in lock['rows']:
        if set(r['files'])!={'raw','zero','before','display','drive'}: raise ValueError('Missing output')
        for name,h in r['files'].values():
            if digest(OUT/name)!=h: raise ValueError(f'Changed prediction {name}')
    return dirs,lock

def clock():
    torch.cuda.synchronize()
    return time.perf_counter()*1000

@lru_cache(maxsize=128)
def icon(yaw):
    # Fixed UI avatar. No mesh, pose or pixels from the target recording.
    body=Sections()
    body.build(dict(size=[4.6,1.88,1.52],shape='saloon',color=np.array([195.,201.,212.]),
        glass=np.array([34.,46.,67.]),cabin=[-.30,.20],bike=False,source_direction=[0]))
    P,f,h,w=orbit(yaw)
    P=P.cpu().numpy()
    p=np.asarray(body.triangles)
    q=(np.stack([-p[...,1],p[...,0],p[...,2]],-1)-P[:3,3])@P[:3,:3]
    uv=np.rint(q[...,:2]*f/q[...,2:]+[w/2,h/2]).astype(np.int32)
    z=q[...,2].mean(1)
    depth=np.full((h,w),np.inf,np.float32)
    color=np.zeros((h,w,3),np.uint8)
    cols=np.array(body.colors).mean(1).clip(0,255)
    for k in z.argsort()[::-1]:
        cv2.fillConvexPoly(color,uv[k],cols[k].tolist())
        cv2.fillConvexPoly(depth,uv[k],float(z[k]))
    return color,depth

def rgb(net,x):
    out=net(x[None].contiguous(memory_format=torch.channels_last))[0][0]
    if not torch.isfinite(out).all(): raise ValueError('Nonfinite prediction')
    return (255*out.permute(1,2,0)).round().byte()

def picture(img):
    return img.cpu().numpy()

def display(state,net,yaw,raw,depth,dyn):
    avatar,ez=icon(yaw)
    ez=torch.as_tensor(ez,device='cuda')
    avatar=torch.as_tensor(avatar,device='cuda')
    front=(depth<ez)&ez.isfinite()
    before=torch.where((ez<depth)[...,None],avatar,raw)
    # Query an independent layer, preserving every initially visible road user.
    x,z,_=features(state,orbit(yaw),cut=True)
    zone=(depth!=z)&~dyn
    clean=torch.where(zone[...,None],rgb(net,x),raw)
    z=torch.where(dyn,depth,z)
    after=torch.where((ez<z)[...,None],avatar,clean)
    assert torch.equal(before[dyn],after[dyn])
    return before,after,dict(covered=int(front.sum()),restored=int((front&(ez<z)).sum()),
                             changed=int(zone.sum()),protected=int(dyn.sum()))

def save(p,img):
    a=picture(img)
    assert a.shape==(360,640,3)
    if not cv2.imwrite(str(p),a[:,:,::-1]): raise IOError(p)
    return p.relative_to(OUT).as_posix(),digest(p)

@torch.inference_mode()
def freeze():
    dirs=split()
    sig=signature(dirs)
    ck=torch.load(OUT/'rv.pt',weights_only=True)
    assert (ck['train'],ck['val'])==(TRAIN,VAL)
    assert ck['model']==sig['code']['shared_model.py'] and ck['encoder']==sig['encoder']
    assert ck['split']==sig['split'] and ck['inputs']=={i:input_digest(dirs[i],True) for i in TRAIN+VAL}
    enc=Backbone()
    net=RV().cuda().eval().to(memory_format=torch.channels_last)
    net.load_state_dict(ck['state'])
    warm=enc.encode(Clip(dirs[VAL[0]]),TIMES[0],'day')
    for a in (117.5,-85,0):
        rgb(net,features(warm,orbit(a))[0])
    rows=[]
    times=[]
    LOCK.unlink(missing_ok=True)
    for i in TEST:
        clip=Clip(dirs[i])
        for light in LIGHTS:
            for t in TIMES:
                folder=OUT/'frozen'/f'{i}-{light}-f{t}'
                folder.mkdir(exist_ok=True,parents=True)
                start=clock()
                state=enc.encode(clip,t,light)
                ms=clock()-start
                drive=state['drive'].clone()
                assert drive.shape==(2,256,256) and drive[1].max()<=2 and (drive[1]==2).any()
                binary=folder/'drive.bin'
                binary.write_bytes(drive.cpu().numpy().tobytes())
                times.append(dict(seed=i,t=t,light=light,encode_ms=ms,
                    changed_cells=int((drive!=state['current']).any(0).sum()),occupied=int((drive[1]==2).sum())))
                for yaw in ANGLES:
                    start=clock()
                    x,z,dyn=features(state,orbit(yaw))
                    raw=rgb(net,x)
                    query_ms=clock()-start
                    ablated=x.clone()
                    ablated[20:]=0
                    zero=rgb(net,ablated)
                    before,after,stats=display(state,net,yaw,raw,z,dyn)
                    paths={'drive':(binary.relative_to(OUT).as_posix(),digest(binary))}
                    for name,img in zip(('raw','zero','before','display'),(raw,zero,before,after)):
                        paths[name]=save(folder/f'{name}{yaw}.png',img)
                    rows.append(dict(seed=i,light=light,t=t,yaw=yaw,files=paths,query_ms=query_ms,**stats))
                assert torch.equal(state['drive'],drive)
                again=rgb(net,features(state,orbit(yaw))[0])
                assert (again.float()-raw).abs().max()<=1
            print(i,light,len(rows),flush=True)
    if sig!=signature(dirs): raise RuntimeError('Inputs changed during inference')
    dump(LOCK,dict(signature=sig,device=torch.cuda.get_device_name(),times=times,rows=rows))
    verify()

if __name__=='__main__':
    freeze()
