"""Geometry640 detail + poles, lossless scene packets and metric ground atlas."""
import argparse
import copy
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.nn import functional as F

import geometry640_sensors as sensors
from geometry640_sensors import WORK, LOGS, CASES, Clip, CausalClip
from geometry640_scene import Scan, View, build_scans, background
from geometry640_profiles import refine, Sections
from geometry640_facades import envelopes
from geometry640_roofs import fit_roofs, complete
from geometry640_poles import find_poles, visible_poles, remove_fragments, draw_poles
from geometry640_texture import cameras, patches, texture
from geometry640_vehicles import shadows

OUT = Path('D:/brilliant/out/check/scene-v2')
BLIND = ['blind-294301-city', 'blind-294302-town', 'blind-294303-city']
TEST_FRAMES = (16, 34, 54)
TEST_YAWS = (-32, 12, 37)
STEP = .05
H, W = 1536, 1024
Z = .06


def plan():
    for name, seq in CASES.items():
        for t in seq:
            yield 'train', name, t
    for d in sorted((WORK/'gaps/logs').iterdir()):
        if d.name.startswith(('gap-', 'hold-')):
            val = d.name.startswith('hold-')
            for t in ((16, 34) if val else (16, 34, 54, 71)):
                yield 'val' if val else 'train', d.name, t
    for name in BLIND:
        for t in TEST_FRAMES:
            yield 'test', name, t


def paths(name):
    if name in CASES:
        return LOGS/name, WORK/name
    root = OUT if name in BLIND else WORK/'gaps'
    return root/'logs'/name, root/'cache'/name


def prepare():
    from detect import Detector
    detector = Detector()
    for name in BLIND:
        log, cache = paths(name)
        clip = Clip(log)
        cache.mkdir(exist_ok=True, parents=True)
        for i in range(max(TEST_FRAMES)+1):
            dst = cache/f'det-{i}.json'
            if not dst.exists():
                det, _ = detector.detect(clip, i)
                dst.write_text(json.dumps(det, default=float))
        print(name, 'detections ready', flush=True)


def measurements(name, t, prior=False, detector=None):
    log, cache = paths(name)
    clip = Clip(log)
    dets = [detector.detect(clip, i)[0] if detector is not None else
            json.loads((cache/f'det-{i}.json').read_text()) for i in range(t+1)]
    stream = CausalClip(log, detections=dets + [[]]*(clip.n-len(dets)),
                        stable_objects=True, merge_fragments=True)
    scans, poses = build_scans(stream, name, t, cache.parent, prior)
    cameras(scans, stream)
    assert scans[-1].t == t == max(s.t for s in scans)
    return scans, poses, dict(lidar=clip.lidar, cameras=clip.calib,
                             can=[r['can'] for r in clip.idx['frames'][:t+1]])


@torch.inference_mode()
def ground(scans, poses, device='cuda'):
    """Inverse project a fixed 5 cm ground grid. Never sample behind a vehicle."""
    y, x = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing='ij')
    xy = torch.stack(((x+.5-W/2)*STEP, (H/2-y-.5)*STEP), -1)
    best = torch.full_like(x, 1e4, dtype=torch.float)
    color = torch.zeros((3,H,W), device=device)
    source = torch.zeros_like(x, dtype=torch.uint8)
    for s, pose in reversed(list(zip(scans, poses))):
        p = torch.as_tensor(pose, device=device)
        a, b = ((xy-p[:2,3])@p[:2,:2]-torch.as_tensor(s.origin[:2],device=device)).unbind(-1)
        r = torch.sqrt(a*a+b*b)
        dz = float(s.origin[2]-Z)
        length = torch.sqrt(r*r+dz*dz)
        rows, cols = s.range.shape
        u = (torch.atan2(a,b)*(cols/(2*np.pi))) % cols
        v = (.5-torch.atan2(torch.full_like(r,dz),r)*(4/np.pi))*(rows-1)
        ix = v.round().long().clamp(0,rows-1)*cols + u.round().long()%cols
        valid = s.valid_rgb & ~s.dynamic & (s.height < .22)
        dist = torch.as_tensor(np.where(valid,s.range,0),device=device).flatten()[ix]
        cost = length+.25*(scans[-1].t-s.t)
        use = (v>=0)&(dist>=length*.88)&(cost<best)
        img = torch.as_tensor(s.color,device=device).permute(2,0,1).float()
        grid = torch.stack((u*(2/cols)-1,v*(2/(rows-1))-1),-1)
        tex = F.grid_sample(torch.cat((img,img[:,:,:1]),2)[None],grid[None],align_corners=True)[0]
        color = torch.where(use,tex,color)
        source = torch.where(use,s.t+1,source)
        best = torch.where(use,cost,best)
    return color.permute(1,2,0).round().byte().cpu().numpy(), source.cpu().numpy()


def markings(rgb, src):
    # Local contrast and asphalt support. White paint candidates, not lane GT.
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    support = (src>0).astype(np.float32)
    blur = lambda x: cv2.blur(x, (21,21))
    avg = blur(gray*support)/np.maximum(blur(support),.01)
    return ((gray>132)&(gray>avg+32)&(avg<162)&(src>0)&
            (np.ptp(rgb,axis=2)<48)).astype(np.uint8)


def teacher(name,t):
    scans, poses, calib = measurements(name,t,name in CASES)
    blocks = envelopes(scans, poses)
    bodies = refine(scans)
    road, src = ground(scans,poses)
    return dict(version=2, name=name, t=t, scans=[vars(s) for s in scans], poses=poses,
                calib=calib, blocks=blocks, roofs=fit_roofs(scans,poses,blocks),
                poles=find_poles(scans,poses), bodies=bodies, prior=name in CASES,
                atlas=[None if a is None else (a[0].data,a[1]) for a in
                       (patches(b,scans) for b in bodies)],
                ground=dict(rgb=road, frame_plus_one=src, lane=markings(road,src),
                            z=Z, step=STEP, axes='right, -ahead, origin at center'))


def dump(scene, path):
    """Preserve array dtype, references (ring directions), and all projection data."""
    arrays, ids = {}, {}
    def encode(a):
        if isinstance(a,np.ndarray):
            if id(a) not in ids:
                key = 'a'+str(len(ids))
                arrays[key] = a
                ids[id(a)] = key
            return {'array':ids[id(a)]}
        if isinstance(a,np.generic):
            return a.item()
        raise TypeError(type(a))
    meta = json.dumps(scene,default=encode,allow_nan=False)
    tmp = path.with_suffix('.partial')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        z.writestr('scene.json',meta)
        for key,a in arrays.items():
            with z.open(key+'.npy','w') as f:
                np.lib.format.write_array(f,a,allow_pickle=False)
    tmp.replace(path)


def load(path):
    with zipfile.ZipFile(path) as z:
        arrays = {}
        def hook(d):
            if list(d)!=['array']:
                return d
            k = d['array']
            if k not in arrays:
                with z.open(k+'.npy') as f:
                    arrays[k]=np.lib.format.read_array(f,allow_pickle=False)
            return arrays[k]
        scene=json.loads(z.read('scene.json'),object_hook=hook)
    assert scene['version']==2
    return scene


def unpack(scene):
    scans=[]
    for fields in scene['scans']:
        s=Scan.__new__(Scan)
        vars(s).update(fields)
        s.surface=s.surface.copy()
        scans.append(s)
    return scans


def replay(scene,yaw,camera=None):
    scans, poses = unpack(scene),scene['poses']
    view=View(WORK,yaw,camera=camera)
    visible=visible_poles(view,scene['poles'])
    remove_fragments(scans,poses,visible)
    blocks,bodies=scene['blocks'],scene['bodies']
    inside=[b for b in blocks if np.all(view.origin[:2]>b[0]) and
            np.all(view.origin[:2]<b[1]) and view.origin[2]<b[2]]
    background(view,scans,poses,inside)
    complete(view,blocks,scene['roofs'])
    draw_poles(view,visible)
    shadows(view,bodies)
    for i,b in enumerate(bodies):
        Sections().insert(view,b,i+16)
    atlas=[None if a is None else (cKDTree(a[0]),a[1]) for a in scene['atlas']]
    texture(view,scans,poses,bodies,atlas)
    return view


def export(part,parts):
    for i,(split,name,t) in enumerate(plan()):
        if i%parts!=part:
            continue
        folder=OUT/'teacher_scene'/split
        folder.mkdir(parents=True,exist_ok=True)
        path=folder/f'{name}-f{t}.zip'
        if path.exists():
            continue
        scene=teacher(name,t)
        dump(scene,path)
        print(path.name,len(scene['bodies']),len(scene['blocks']),scene['ground']['lane'].sum(),flush=True)
        del scene


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--prepare',action='store_true')
    ap.add_argument('--part',type=int,default=0)
    ap.add_argument('--parts',type=int,default=1)
    args=ap.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    if args.prepare:
        prepare()
    else:
        export(args.part,args.parts)
