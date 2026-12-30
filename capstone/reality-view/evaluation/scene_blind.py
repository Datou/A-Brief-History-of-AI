"""Predict without reading the teacher or simulation. Freeze before reference replay."""
import json
import hashlib
from pathlib import Path
from time import perf_counter
import cv2
import torch
import numpy as np
from scene_packet import BLIND, TEST_FRAMES, TEST_YAWS, OUT, paths, plan
from scene_predict import restore, predict
from scene_gpu import gl, Renderer


def fingerprint(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(folder,renderer,yaw):
    folder.mkdir(exist_ok=True,parents=True)
    rgb,z,owner=renderer.render(yaw)
    assert rgb.shape==(360,640,3) and np.isfinite(z).all()
    assert cv2.imwrite(str(folder/'student.png'),rgb[:,:,::-1])
    np.savez_compressed(folder/'student.npz',depth=z,owner=owner)


def blind():
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    model,ck=restore()
    train=set(p.split('-f')[0] for p in ck['train']+ck['val'])
    assert train.isdisjoint(BLIND) and set(ck['yaws']).isdisjoint(TEST_YAWS)
    seeds=lambda names:{json.loads((paths(n)[0]/'index.json').read_text())['seed'] for n in names}
    assert seeds(train).isdisjoint(seeds(BLIND))
    ctx=gl.create_standalone_context()
    durations=[]
    queries=[]
    files=[OUT/'scene_student.pt']
    for name in BLIND:
        for t in TEST_FRAMES:
            start=perf_counter()
            state=predict(model,name,t)
            assembled=perf_counter()
            renderer=Renderer(ctx,state)
            ctx.finish()
            durations.append(dict(clip=name,t=t,build_ms=(assembled-start)*1000,
                                  upload_and_bake_ms=(perf_counter()-assembled)*1000))
            key=f'{name}-f{t}'
            for yaw in TEST_YAWS:
                folder=OUT/'blind'/f'{key}-yaw{yaw}'
                save(folder,renderer,yaw)
                files.extend([folder/'student.png',folder/'student.npz'])
            cv2.imwrite(str(OUT/'blind'/(key+'-road.png')),state['road'][:,:,::-1])
            cv2.imwrite(str(OUT/'blind'/(key+'-support.png')),state['observed'])
            cv2.imwrite(str(OUT/'blind'/(key+'-lanes.png')),state['lane'])
            first=renderer.render(-32,layers=False)
            for yaw in np.linspace(-180,180,60,endpoint=False):
                tic=perf_counter()
                renderer.render(float(yaw),pitch_deg=12.5,layers=False)
                queries.append((perf_counter()-tic)*1000)
            assert np.array_equal(first,renderer.render(-32,layers=False))
            renderer.close()
            del state
            print(durations[-1],flush=True)
    info=dict(device=ctx.info['GL_RENDERER'],step=ck['step'],times=durations,
              query_ms=np.percentile(queries,[50,95,100]).tolist(),n=len(queries),
              test_seeds=sorted(seeds(BLIND)),train_and_val_seeds=sorted(seeds(train)),
              train_yaws=ck['yaws'],test_yaws=TEST_YAWS,
              sha256={str(f.relative_to(OUT)):fingerprint(f) for f in files})
    (OUT/'frozen.json').write_text(json.dumps(info,indent=2))


if __name__=='__main__':
    blind()
