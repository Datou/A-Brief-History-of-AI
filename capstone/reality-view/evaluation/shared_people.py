"""Controlled pedestrian regression plus a separate seed and held-out yaws."""
import json,os,subprocess
from concurrent.futures import ThreadPoolExecutor
from shared_display import *
from shared_eval import HERE
from gap_audit import read
from shared_score import sheet

def fixture(second=False):
    global D,ROOT,YAWS
    seed=446804 if second else 436702
    D=OUT/f'people/stress-{seed}-city'
    ROOT=OUT/('ped-extra' if second else 'ped-check')
    YAWS=tuple(a+(7 if second else 0) for a in (15,45,60,75,90,105,120,135))
    print('Controlled fixture',seed,YAWS,flush=True)

def heldout():
    global D,ROOT,YAWS
    D=OUT/'people/stress-457905-city'
    ROOT=OUT/'ped-holdout'
    ROOT.mkdir(parents=True,exist_ok=True)
    YAWS=(31,49,64,79,94,109,124,139)

@torch.inference_mode()
def predict():
    verify()
    net=RV().cuda().eval().to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load(OUT/'rv.pt',weights_only=True)['state'])
    clip=Clip(D)
    enc=Backbone()
    rows=[]
    ROOT.mkdir(exist_ok=True)
    for t in TIMES:
        state=enc.encode(clip,t,'day')
        drive=state['drive'].clone()
        bounds=object_bounds(state)
        for yaw in YAWS:
            x,z,dyn=features(state,orbit(yaw))
            raw=rgb(net,x)
            b,a,stats=draw(raw,x,z,yaw,bounds)
            files={k:save(ROOT/f'{t}-{yaw}-{k}.png',torch.from_numpy(pic)) for k,pic in [('before',b),('after',a)]}
            files['dyn']=save(ROOT/f'{t}-{yaw}-dyn.png',dyn.byte()[...,None].expand(-1,-1,3)*255)
            rows.append(dict(t=t,yaw=yaw,files=files,**stats))
        assert torch.equal(state['drive'],drive)
    dump(ROOT/'lock.json',dict(frozen=digest(LOCK),display=digest(HERE/'shared_display.py'),
                              ranges=digest(D/'ranges.bin'),rows=rows))

def reference(yaw):
    from geometry640_reference import ego,orbit_camera
    src=json.loads((D/'index.json').read_text())
    frames=json.loads((D/'_audit_labels.json').read_text(encoding='utf-8'))['frames']
    cov=json.loads((D/'_coverage.json').read_text())
    P,K,_=orbit_camera(yaw)
    items=[]
    for t in TIMES:
        f=frames[t]
        q=np.linalg.inv(ego(frames[0]['ego']))@ego(f['ego'])@P
        # Four injected participants are captured with a standing pose.
        prev=dict(frames[t-1],pedestrians=f['pedestrians'])
        items.append(dict(frame=t,t=f['t'],audit=f,previous_audit=prev,c2world0=q.tolist()))
    plan=dict(evaluation_only=True,trace_source_labels=True,trace_instances=True,
        lighting='day',policy=cov['catalog']['policy'],seed=src['seed'],type=src['type'],
        clipSec=src['clipSec'],initial_ego=frames[0]['ego'],ego_samples=[f['ego'] for f in frames],
        hz=src['hz'],first_t=frames[0]['t'],width=640,height=360,K=K.tolist(),frames=items,calib=[])
    folder=ROOT/str(yaw)
    folder.mkdir(exist_ok=True)
    script=HERE/'render_ego_probe.mjs'
    # Actors are moved into the road for a single capture tick. Restart replay
    # for each pose so that these temporary poses cannot trigger a later crash.
    for item in items:
        t=item['frame']
        fp=folder/f'plan-{t}.json'
        dump(fp,dict(plan,frames=[item]))
        stamp=folder/f'complete-{t}'
        sig=digest(fp)+digest(script)
        if not stamp.exists() or stamp.read_text()!=sig:
            subprocess.run(['node',script,'--port='+os.getenv('RV_PORT','5189'),f'--plan={fp}',f'--out={folder}'],
                check=True,stdout=subprocess.DEVNULL)
            checks=json.loads((folder/'render-checks.json').read_text())['checks']
            assert len(checks)==1 and checks[0]['frame']==t
            dump(folder/f'check-{t}.json',checks)
            stamp.write_text(sig)
    return folder

def audit():
    lock=json.loads((ROOT/'lock.json').read_text())
    assert lock['frozen']==digest(LOCK) and lock['display']==digest(HERE/'shared_display.py')
    rows=lock['rows']
    assert lock['ranges']==digest(D/'ranges.bin')
    assert [(r['t'],r['yaw']) for r in rows]==[(t,a) for t in TIMES for a in YAWS]
    with ThreadPoolExecutor(max_workers=3) as pool:
        refs=dict(zip(YAWS,pool.map(reference,YAWS)))
    for r in rows:
        t,a=r['t'],r['yaw']
        for path,h in r['files'].values(): assert digest(OUT/path)==h
        b,after,dyn=[read(OUT/r['files'][k][0]) for k in ('before','after','dyn')]
        k=read(refs[a]/f'classes-{t:05}.png')[:,:,0]
        ped=k==4
        changed=np.any(b!=after,axis=2)
        r.update(ped=int(ped.sum()),dyn_hit=int((ped&(dyn[:,:,0]>0)).sum()),
             ped_changed=int((ped&changed).sum()),traffic_changed=int((np.isin(k,[2,3,4])&changed).sum()))
    dump(ROOT/'audit.json',rows)
    assert any(r['changed'] and r['ped'] for r in rows),'No visible pedestrians in active cutaways'
    for subset in [rows,[r for r in rows if r['changed']]]:
        print(len(subset),{key:sum(r[key] for r in subset) for key in ('ped','dyn_hit','ped_changed','traffic_changed')})
    row=max((r for r in rows if r['changed']),key=lambda r:r['ped'])
    t,a=row['t'],row['yaw']
    print(t,a)
    sheet(ROOT/'example.png',[(('Display / controlled pedestrians',OUT/row['files']['after'][0]),
        ('Simulator reference / same pose',refs[a]/f'truth-with-ego-{t:05}.png'))])
    if any(r['traffic_changed'] for r in rows): raise ValueError('Road user pixels changed')

if __name__=='__main__':
    for second in (False,True):
        fixture(second)
        predict()
        audit()

