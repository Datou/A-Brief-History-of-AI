"""Compare static surfels with the frozen RGB+ANNA model. No fitting."""
import json
import sys
import torch

from check_road_visibility import (CLIPS, OUT, chase, validate, report, load_frozen,
                                   prepare, device, road_occlusion)
from static_surfels import static_surfels, replace_context, replace_facades

DEST=OUT.parent/'reality-static-20261213'


def refresh_viewer():
    """Update frame labels for the offline viewer, without fetching JSON via HTTP."""
    metrics={}
    for path in sorted(DEST.glob('t*.json')):
        result=json.loads(path.read_text())
        if 'rows' not in result:
            continue
        for r in result['rows']:
            metrics.setdefault(path.stem,{}).setdefault(r['frame'],{})[r['mode']]=[
                round(100*r['building_depth_ok_supported'],2),round(100*r['building_depth_ok'],2),
                round(r['full_l1'],4)]
    (DEST/'metrics.js').write_text('const metrics='+json.dumps(metrics)+';')


def variants(model,stream,f,k):
    data=device(prepare(stream,f,k)[0])
    assert not ((data['source_frames']==f)&(data['source_cameras']==k)).any()
    g,_=model(data)
    panels,counts=static_surfels(stream,data,f,bridge=True)
    surfels={key:value[:counts['static']] for key,value in panels.items()}
    assert all(torch.isfinite(t).all() for t in panels.values())
    assert (panels['scales']>0).all()
    assert torch.allclose(panels['quats'].norm(dim=1),torch.ones_like(panels['opacities']),atol=1e-5)
    if f==5 and k==5:
        name=stream.clip.dir.replace('\\','/').split('/')[-1]
        (DEST/name).mkdir(exist_ok=True,parents=True)
        (DEST/name/'counts.json').write_text(json.dumps(counts,indent=2))
    blocked=road_occlusion(data)
    alt,_=model(dict(data,road_occluded=blocked))
    return data,dict(original=g,static=replace_context(g,data,surfels),facades=replace_facades(g,data,surfels),
                     panels=replace_facades(g,data,panels),panels_boxes=replace_facades(alt,data,panels),
                     static_boxes=replace_context(alt,data,surfels))


if __name__=='__main__':
    model=load_frozen()
    DEST.mkdir(exist_ok=True,parents=True)
    for clip in CLIPS:
        report(chase(model,clip,variants,DEST),clip,DEST)
    refresh_viewer()
    if '--chase-only' not in sys.argv:
        report(validate(model,variants),'heldout',DEST)
