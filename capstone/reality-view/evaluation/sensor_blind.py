"""Render held-out sensor captures with no teacher or simulator metadata."""
import json
from pathlib import Path
import cv2
import numpy as np
from time import perf_counter
from sensor_predict import restore,predict,ROOT
from scene_gpu import gl,Renderer


def main():
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=ROOT); ap.add_argument('--model',type=Path,default=None); ap.add_argument('--out',type=Path,default=None); a=ap.parse_args()
    a.model=a.model or a.root/'model-random'/'best.pt'; a.out=a.out or a.root/'blind'
    model=restore(a.model); ctx=gl.create_standalone_context(); rows=[]
    names=sorted(p.parent.name for p in (a.root/'logs').glob('*/index.json') if p.parent.name.startswith(('unseen-','blind-')))
    for name in names:
        # f18 is retained because the held-out captures contain a pedestrian
        # there.  The other four frames cover the ordinary scene cadence.
        for t in (16,18,34,54,71):
            tic=perf_counter(); state=predict(model,name,t,a.root); built=perf_counter(); rend=Renderer(ctx,state); uploaded=perf_counter()
            folder=a.out/f'{name}-f{t}'; folder.mkdir(parents=True,exist_ok=True)
            for yaw in (-32,12,37):
                rgb,z,o=rend.render(yaw,surface_priority=True)
                key=folder/f'yaw{yaw}'
                cv2.imwrite(str(key.with_suffix('.png')),rgb[:,:,::-1]); np.savez_compressed(key.with_suffix('.npz'),depth=z,owner=o)
            rows.append(dict(clip=name,frame=t,build_ms=(built-tic)*1000,upload_ms=(perf_counter()-uploaded)*1000,
                             bodies=len(state['bodies']),people=sum(bool(x.get('person')) for x in state['bodies']),
                             bikes=sum(bool(x.get('bike')) for x in state['bodies']),roofs=len(state['roofs'])))
            print(rows[-1],flush=True); rend.close()
    (a.out/'summary.json').write_text(json.dumps(dict(sensor_only=True,model=str(a.model),rows=rows),indent=2))


if __name__=='__main__':main()
