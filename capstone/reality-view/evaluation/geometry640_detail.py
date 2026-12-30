"""Current-frame refinement, completely independent of reference and old renders."""
import argparse
import json
import cv2
import numpy as np
from PIL import Image
from geometry640_scene import View, background, build_scans
from geometry640_sensors import WORK, CASES, make_stream
from geometry640_vehicles import shadows
from geometry640_profiles import refine, Sections
from geometry640_facades import envelopes, draw_envelopes
from geometry640_roofs import fit_roofs, complete
from geometry640_texture import cameras, texture, patches
from geometry640_render import save, serialize
from geometry640_poles import find_poles, remove_fragments, draw_poles, visible_poles


def run(name,t,work=WORK,repair_poles=False):
    stream=make_stream(name,t,work)
    scans,poses=build_scans(stream,name,t,work,True)
    cameras(scans,stream)
    bodies=refine(scans)
    atlases=[patches(b,scans) for b in bodies]
    blocks=envelopes(scans,poses)
    roofs=fit_roofs(scans,poses,blocks)
    poles=find_poles(scans,poses) if repair_poles else []
    surfaces=[s.surface.copy() for s in scans]
    if repair_poles:
        print(name,t,'poles',json.dumps(poles,default=serialize),flush=True)
    for yaw in (0,-45,120):
        folder=work/('poles' if repair_poles else 'detail')/f'{name}-f{t}-yaw{yaw}'
        folder.mkdir(parents=True,exist_ok=True)
        view=View(work,yaw)
        visible=visible_poles(view,poles)
        for s,mask in zip(scans,surfaces):
            s.surface=mask.copy()
        remove_fragments(scans,poses,visible)
        interiors=[b for b in blocks if np.all(view.origin[:2]>b[0])
                   and np.all(view.origin[:2]<b[1]) and view.origin[2]<b[2]]
        background(view,scans,poses,interiors)
        raw=view.image.copy(),view.z.copy(),view.owner.copy()
        for label in (('untextured',) if repair_poles else ('shape','untextured')):
            if label=='shape':
                draw_envelopes(view,blocks)
            else:
                view.image,view.z,view.owner=raw
                complete(view,blocks,roofs)
                draw_poles(view,visible)
            shadows(view,bodies)
            for i,b in enumerate(bodies):
                Sections().insert(view,b,i+16)
            ids=view.owner.copy()
            for i,b in enumerate(bodies):
                view.owner[ids==i+16]=3 if b['bike'] else 2
            save(view,folder,label)
        view.owner=ids
        alpha,mirrored=texture(view,scans,poses,bodies,atlases)
        save(view,folder,'reconstructed')
        Image.fromarray(alpha).save(folder/'weights.png')
        Image.fromarray(mirrored).save(folder/'mirrored.png')
        info=dict(name=name,t=t,yaw=yaw,frames=[s.t for s in scans],
                  bodies=bodies,roofs=roofs,interior=bool(interiors),poles=visible)
        (folder/'geometry.json').write_text(json.dumps(info,indent=2,default=serialize))
    print(name,t,[b['shape'] for b in bodies],[(round(r['x'],1),round(r['lo'],1),round(r['eave'],1),round(r['rise'],1)) for r in roofs],flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--clips',nargs='+',default=list(CASES))
    ap.add_argument('--frames',type=int,nargs='+')
    ap.add_argument('--repair-poles',action='store_true')
    args=ap.parse_args()
    cv2.setNumThreads(2)
    for name in args.clips:
        for t in reversed(CASES[name]):
            if not args.frames or t in args.frames:
                run(name,t,repair_poles=args.repair_poles)
