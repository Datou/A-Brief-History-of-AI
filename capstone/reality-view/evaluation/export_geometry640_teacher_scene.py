"""Export geometry640 into a camera-independent teacher_scene package.

The package contains fitted vehicle/building/roof primitives, textured static
surface samples, vehicle texture atlas samples, and rendered multi-view labels.
It is an offline teacher artifact. Runtime code never calls this exporter.
"""
import argparse, json, re, sys
from pathlib import Path
import numpy as np
from PIL import Image

ROOT=Path.home()/'.codex/data/reality-geometry640-20261227'
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'autolabel'),
             str(Path(__file__).resolve().parents[1]/'unified')]
from geometry640_sensors import make_stream, LOGS
from geometry640_scene import build_scans, transform
from geometry640_texture import cameras, patches


def read_json(path): return json.loads(path.read_text())


def parse(name):
    m=re.match(r'(.+)-f(\d+)-yaw(-?\d+)$',name)
    return (m.group(1),int(m.group(2)),int(m.group(3))) if m else None


def pack_scene(base, folders, out, include_points=True):
    meta=read_json(folders[0]/'geometry.json'); clip,frame=meta['name'],meta['t']
    bodies=meta.get('bodies',[]); roofs=meta.get('roofs',[]); buildings=[]
    # detail geometry.json carries roofs and the parametric building bounds in
    # the earlier geometry640 output. Recover bounds when they are present.
    legacy=ROOT/'results'/f'{clip}-f{frame}-yaw0'/'geometry.json'
    if legacy.exists(): buildings=read_json(legacy).get('buildings',[])
    if not buildings:
        # A roof is still a valid static scene primitive if legacy envelopes
        # are absent. Keep an empty building list with explicit metadata.
        buildings=[]

    yaws=[]; rgbs=[]; depths=[]; owners=[]; weights=[]; mirrored=[]
    for folder in folders:
        yaw=parse(folder.name)[2]; yaws.append(yaw)
        rgbs.append(np.asarray(Image.open(folder/'reconstructed.png').convert('RGB'),np.uint8))
        with np.load(folder/'reconstructed.npz') as z:
            depths.append(z['depth'].astype(np.float32)); owners.append(z['owner'].astype(np.uint8))
        weights.append(np.asarray(Image.open(folder/'weights.png').convert('L'),np.uint8)
                       if (folder/'weights.png').exists() else np.zeros((360,640),np.uint8))
        mirrored.append(np.asarray(Image.open(folder/'mirrored.png').convert('L'),np.uint8)
                        if (folder/'mirrored.png').exists() else np.zeros((360,640),np.uint8))

    static_xyz=np.zeros((0,3),np.float32); static_rgb=np.zeros((0,3),np.uint8)
    atlas_xyz=np.zeros((0,3),np.float32); atlas_rgb=np.zeros((0,3),np.uint8); atlas_body=[]
    if include_points:
        stream=make_stream(clip,frame,ROOT); scans,poses=build_scans(stream,clip,frame,ROOT,True)
        cameras(scans,stream)
        xyz=[]; rgb=[]
        for scan,pose in zip(scans,poses):
            mask=scan.surface[::2,::2]
            p=scan.unit[::2,::2][mask]*scan.range[::2,::2][mask,None]+scan.origin
            xyz.append(transform(p,pose).astype(np.float32)); rgb.append(scan.color[::2,::2][mask].astype(np.uint8))
        if xyz: static_xyz=np.concatenate(xyz); static_rgb=np.concatenate(rgb)
        for b in bodies:
            bb=dict(b); bb['T']=np.asarray(bb['T'],np.float32); bb['size']=np.asarray(bb['size'],np.float32)
            atlas=patches(bb,scans); atlas_body.append(dict(offset=int(len(atlas_xyz)),count=0))
            if atlas is not None:
                p,c=atlas[0].data.astype(np.float32),np.asarray(atlas[1],np.uint8)
                atlas_xyz=np.concatenate([atlas_xyz,p]); atlas_rgb=np.concatenate([atlas_rgb,c])
                atlas_body[-1]['count']=int(len(p))

    arrays=dict(yaws=np.asarray(yaws,np.int16), rendered_rgb=np.stack(rgbs), rendered_depth=np.stack(depths),
                rendered_owner=np.stack(owners), rendered_texture_weight=np.stack(weights),
                rendered_mirror_weight=np.stack(mirrored), static_xyz=static_xyz, static_rgb=static_rgb,
                atlas_xyz=atlas_xyz, atlas_rgb=atlas_rgb)
    npz=out.with_suffix('.npz'); np.savez_compressed(npz,**arrays)
    package=dict(version='geometry640-teacher-scene-v1',clip=clip,frame=frame,
                 source_logs=str(LOGS/clip),sensor_frames=meta.get('frames',meta.get('sensor_frames',[])),
                 bodies=bodies,roofs=roofs,buildings=buildings,atlas_body=atlas_body,
                 arrays=npz.name,rendered_yaws=yaws,static_points=int(len(static_xyz)),atlas_points=int(len(atlas_xyz)),
                 teacher='geometry640 detail renderer',inputs=['RGB','LiDAR','CAN','calibration'])
    out.write_text(json.dumps(package,indent=2,default=lambda x:x.tolist() if hasattr(x,'tolist') else x))
    return package


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--source',type=Path,default=ROOT/'detail')
    ap.add_argument('--out',type=Path,required=True); ap.add_argument('--no-points',action='store_true')
    a=ap.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    groups={}
    for p in sorted(a.source.iterdir()):
        key=parse(p.name)
        if key and (p/'geometry.json').exists() and (p/'reconstructed.npz').exists(): groups.setdefault(key[:2],[]).append(p)
    index=[]
    for (clip,frame),folders in sorted(groups.items()):
        out=a.out/f'{clip}-f{frame:03d}.json'; pack_scene(ROOT,folders,out,not a.no_points); index.append(dict(file=out.name,clip=clip,frame=frame))
        print(clip,frame,len(folders),flush=True)
    (a.out/'index.json').write_text(json.dumps(dict(version='geometry640-teacher-scene-index-v1',scenes=index),indent=2))
    print('DONE',len(index))


if __name__=='__main__': main()
