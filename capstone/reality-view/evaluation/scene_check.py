"""Packet replay checks, multi-view training labels and blind teacher renders."""
import json
from pathlib import Path
import cv2
import numpy as np
from scene_packet import OUT, WORK, CASES, TEST_YAWS, load, replay, plan
from geometry640_render import save


def run():
    cv2.setNumThreads(1)
    stats=[]
    for split,name,t in plan():
        key=f'{name}-f{t}'
        scene=load(OUT/'teacher_scene'/split/(key+'.zip'))
        yaws=TEST_YAWS if split=='test' else (-45,0,120)
        for yaw in yaws:
            folder=OUT/'geometry640'/split/f'{key}-yaw{yaw}'
            folder.mkdir(exist_ok=True,parents=True)
            if not (folder/'teacher.npz').exists():
                save(replay(scene,yaw),folder,'teacher')
            if name in CASES:
                ref=WORK/'poles'/folder.name
                diff=cv2.absdiff(cv2.imread(str(folder/'teacher.png')),cv2.imread(str(ref/'reconstructed.png')))
                with np.load(folder/'teacher.npz') as a,np.load(ref/'reconstructed.npz') as b:
                    stats.append(dict(view=folder.name,rgb_max=int(diff.max()),rgb_l1=float(diff.mean()/255),
                                      depth_max=float(abs(a['depth']-b['depth']).max()),
                                      owner_mismatch=int((a['owner']!=b['owner']).sum())))
        print(key,stats[-1] if name in CASES else split,flush=True)
        (OUT/'replay_checks.json').write_text(json.dumps(stats,indent=2))


if __name__=='__main__':
    run()
