"""Freeze paired off/on views in one pass. Evaluate references only after locking."""
from concurrent.futures import ThreadPoolExecutor
import argparse
from shared_layers import *
import shared_people as people
from shared_data import input_digest

FOLDER=OUT/'layers'
CATEGORIES={'vehicle':2,'motorcycle':3,'person':4}

def plan():
    for setup in (lambda: people.fixture(False),lambda: people.fixture(True),people.heldout):
        setup()
        yield people.D,people.ROOT,people.YAWS

def signature():
    return dict(frozen=digest(LOCK),code={n:digest(HERE/n) for n in
        ['shared_display.py','shared_layers.py','shared_people.py','shared_people.mjs']},
        inputs={root.name:[digest(d/'ranges.bin'),digest(d/'index.json')] for d,root,_ in plan()})

@torch.inference_mode()
def run_test():
    dirs,_=verify()
    sig=signature()
    assert len(set(v[0] for v in sig['inputs'].values()))==3
    net=RV().cuda().eval().to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load(OUT/'rv.pt',weights_only=True)['state'])
    enc=Backbone()
    FOLDER.mkdir(exist_ok=True)
    rows=[]
    for d,root,yaws in plan():
        name=root.name
        clip=Clip(d)
        for t in TIMES:
            state=enc.encode(clip,t,'day')
            drive=state['drive'].clone()
            bounds=object_bounds(state)
            for yaw in yaws:
                start=clock()
                before,out,n=layers(state,net,yaw,bounds)
                elapsed=clock()-start
                p,h=save(FOLDER/f'{name}-{t}-{yaw}.png',torch.from_numpy(out))
                src,bh=save(FOLDER/f'{name}-{t}-{yaw}-off.png',torch.from_numpy(before))
                assert torch.equal(drive,state['drive'])
                if n==0: assert np.array_equal(before,out)
                rows.append(dict(name=name,t=t,yaw=yaw,path=p,sha=h,src=src,src_sha=bh,hidden=n,ms=elapsed))
        print(name,len(rows),flush=True)
    assert sig==signature()
    dump(FOLDER/'lock.json',dict(rows=rows,signature=sig))
    for light in LIGHTS:
        state=enc.encode(Clip(dirs[VAL[0]]),18,light)
        drive=state['drive'].clone()
        bounds=object_bounds(state)
        for yaw in range(8,69):
            b,a,n=layers(state,net,yaw,bounds)
            save(FOLDER/f'{light}-off-{yaw}.png',torch.from_numpy(b))
            save(FOLDER/f'{light}-on-{yaw}.png',torch.from_numpy(a))
            if yaw==24: assert np.array_equal(b,a)
            if yaw==37: assert np.any(b!=a)
        assert torch.equal(drive,state['drive'])

def summarize(rows):
    result={}
    for group in CATEGORIES:
        n,changed,b,a,better,worse=np.sum([r[group] for r in rows],axis=0)
        result[group]=dict(visible=int(n),changed=int(changed),before=b/n if n else None,
            after=a/n if n else None,improved_objects=int(better),worse_objects=int(worse))
    result['active']=sum(r['changed']>0 for r in rows)
    result['total']=len(rows)
    result['active_ms_p50']=float(np.median([r['ms'] for r in rows if r['changed']]))
    return result

def score_test():
    verify()
    lock=json.loads((FOLDER/'lock.json').read_text())
    assert lock['signature']==signature()
    rows=lock['rows']
    assert [(r['name'],r['t'],r['yaw']) for r in rows]==[
        (root.name,t,a) for _,root,angles in plan() for t in TIMES for a in angles]
    for r in rows:
        assert digest(OUT/r['path'])==r['sha'] and digest(OUT/r['src'])==r['src_sha']
    people.heldout()
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(people.reference,people.YAWS))
    for r in rows:
        t,yaw,name=r['t'],r['yaw'],r['name']
        ref=OUT/name/str(yaw)
        gt=read(ref/f'truth-with-ego-{t:05}.png').astype(float)
        cls=read(ref/f'classes-{t:05}.png')
        k=cls[:,:,0]
        ids=cls[:,:,1].astype(int)+256*cls[:,:,2].astype(int)
        b,a=read(OUT/r['src']),read(OUT/r['path'])
        changed=(a!=b).any(2)
        r['changed']=int(changed.sum())
        if not r['hidden']: assert not r['changed']
        delta=np.abs(a-gt).sum(2)-np.abs(b-gt).sum(2)
        for group,code in CATEGORIES.items():
            roi=k==code
            effects=[delta[roi&(ids==idx)].sum() for idx in np.unique(ids[roi&changed]) if idx]
            r[group]=[int(roi.sum()),int((changed&roi).sum()),
                *[float(np.abs(img[roi]-gt[roi]).sum()/765) for img in (b,a)],
                sum(int(v<0) for v in effects),sum(int(v>0) for v in effects)]
        if (name,t,yaw) in [('ped-extra',55,82),('ped-check',36,120),('ped-extra',71,67)]:
            sheet(FOLDER/f'compare-{name}-{t}.png',[
                (('Cutaway off',OUT/r['src']),('Conservative pixel guard',OUT/name/f'{t}-{yaw}-after.png')),
                (('Second depth layer',OUT/r['path']),('Simulator / physical occlusion',ref/f'truth-with-ego-{t:05}.png'))])
    hold=[r for r in rows if r['name']=='ped-holdout']
    summary={'development':summarize([r for r in rows if r not in hold]),'holdout':summarize(hold)}
    print(summary,flush=True)
    dump(FOLDER/'audit.json',dict(summary=summary,rows=rows))
    (FOLDER/'index.html').write_text((HERE/'shared_viewer.html').read_text(encoding='utf-8'),encoding='utf-8')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--score-only',action='store_true')
    if not parser.parse_args().score_only: run_test()
    score_test()
