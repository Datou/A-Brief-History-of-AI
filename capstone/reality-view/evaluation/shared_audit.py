"""Post-freeze replay and independent audit of visible road users."""
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
from gap_audit import read
from shared_eval import verify, dump, OUT, LOCK, digest, HERE
from shared_data import replay

def audit():
    dirs,lock=verify()
    ui=json.loads((OUT/'ui.json').read_text())
    sweep=json.loads((OUT/'sweep.json').read_text())
    assert ui['frozen']==sweep['frozen']==digest(LOCK)
    assert ui['display']==sweep['display']==digest(HERE/'shared_display.py')
    rows=[dict(r,light='day') for r in sweep['rows'] if r['changed']]
    for r in ui['rows']:
        for path,h in r['files'].values(): assert digest(OUT/path)==h
        if r['changed']:
            rows.append(dict(r,before=r['files']['before'][0],after=r['files']['after'][0]))
    jobs=sorted(set((r['seed'],r['light'],r['yaw']) for r in rows))
    with ThreadPoolExecutor(max_workers=2) as pool:
        refs=dict(zip(jobs,pool.map(lambda a: replay(dirs[a[0]],*a[1:]),jobs)))
    for r in rows:
        folder=refs[r['seed'],r['light'],r['yaw']]
        classes=read(folder/f"classes-{r['t']:05}.png")[:,:,0]
        changed=np.any(read(OUT/r['before'])!=read(OUT/r['after']),axis=2)
        assert int(changed.sum())==r['changed']
        r['overlap']={k:int((np.isin(classes,v)&changed).sum()) for k,v in
                      [('car',[2]),('motorcycle',[3]),('pedestrian',[4,6])]}
        r['visible']={k:int(np.isin(classes,v).sum()) for k,v in
                      [('car',[2]),('motorcycle',[3]),('pedestrian',[4,6])]}
        r['actor_pixels']=sum(r['visible'].values())
        if sum(r['overlap'].values()): print('CHECK',r['before'],r['overlap'])
    dump(OUT/'cut-audit.json',rows)
    print('changed/total sweep',sum(bool(r['changed']) for r in sweep['rows']),len(sweep['rows']))
    print('visible user pixels',sum(r['actor_pixels'] for r in rows),
          'overlap',sum(sum(r['overlap'].values()) for r in rows))
    if any(sum(r['overlap'].values()) for r in rows):
        raise ValueError('Visible road user changed by cutaway')

if __name__=='__main__': audit()
