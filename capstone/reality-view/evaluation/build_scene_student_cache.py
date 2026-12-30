"""Build RGB/LiDAR/CAN -> camera-independent teacher scene-state records."""
import argparse, json, sys
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

ROOT=Path.home()/'.codex/data/reality-geometry640-20261229'
SCENE_ROOT=Path('D:/brilliant/out/check/geometry640-teacher-scene-20261229')
LOGS=Path('E:/reality-data/rgb-reviewed-20261207')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'autolabel'))
from clip import Clip

BODY_SLOTS=12; ROOF_SLOTS=12; BUILDING_SLOTS=12
BODY_DIM=21; ROOF_DIM=16; BUILDING_DIM=12
STATE_DIM=BODY_SLOTS*BODY_DIM+ROOF_SLOTS*ROOF_DIM+BUILDING_SLOTS*BUILDING_DIM


def one_hot_shape(shape):
    names=('saloon','crossover','long','bus','square','bike')
    x=np.zeros(6,np.float32)
    if shape in names:x[names.index(shape)]=1
    return x


def encode_body(b):
    T=np.asarray(b['T'],np.float32); axis=T[:2,0]; norm=max(float(np.linalg.norm(axis)),1e-6)
    x=np.zeros(BODY_DIM,np.float32); x[0]=1
    x[1:4]=T[:3,3]/50.; x[4:6]=axis/norm; x[6:9]=np.asarray(b['size'],np.float32)/10.
    x[9:12]=np.asarray(b['color'],np.float32)/255.; x[12:14]=np.asarray(b.get('cabin',[-.3,.2]),np.float32)
    x[14]=float(bool(b.get('bike',False))); x[15:21]=one_hot_shape(b.get('shape',''))
    return x


def encode_roof(r):
    x=np.zeros(ROOF_DIM,np.float32); x[0]=1
    x[1:7]=np.asarray([r['x'],r['far'],r['lo'],r['hi'],r['eave'],r['rise']],np.float32)/50.
    x[7]=float(bool(r.get('shed',False))); x[8:11]=np.asarray(r.get('wall',[0,0,0]),np.float32)/255.
    x[11:14]=np.asarray(r.get('top',[0,0,0]),np.float32)/255.; x[14]=float(r.get('sign',1)); x[15]=min(1.,float(r.get('support',0))/3000.)
    return x


def encode_building(b):
    x=np.zeros(BUILDING_DIM,np.float32)
    if len(b)!=5:return x
    lo,hi,h,wall,top=b; x[0]=1; x[1:3]=np.asarray(lo,np.float32)/50.; x[3:5]=np.asarray(hi,np.float32)/50.; x[5]=float(h)/20.; x[6:9]=np.asarray(wall,np.float32)/255.; x[9:12]=np.asarray(top,np.float32)/255.; return x


def scene_vector(meta):
    out=np.zeros(STATE_DIM,np.float32); k=0
    bodies=sorted(meta.get('bodies',[]),key=lambda z:int(z.get('id',0)))[:BODY_SLOTS]
    for i in range(BODY_SLOTS):
        if i<len(bodies): out[k:k+BODY_DIM]=encode_body(bodies[i])
        k+=BODY_DIM
    k=BODY_SLOTS*BODY_DIM
    roofs=meta.get('roofs',[])[:ROOF_SLOTS]
    for i in range(ROOF_SLOTS):
        if i<len(roofs): out[k:k+ROOF_DIM]=encode_roof(roofs[i])
        k+=ROOF_DIM
    k=BODY_SLOTS*BODY_DIM+ROOF_SLOTS*ROOF_DIM
    buildings=meta.get('buildings',[])[:BUILDING_SLOTS]
    for i in range(BUILDING_SLOTS):
        if i<len(buildings): out[k:k+BUILDING_DIM]=encode_building(buildings[i])
        k+=BUILDING_DIM
    return out


def resize_image(path):
    x=np.asarray(Image.open(path).convert('RGB').resize((64,48),Image.Resampling.BILINEAR),np.float32)/255.; return x.transpose(2,0,1)


def make_record(meta_path):
    meta=json.loads(meta_path.read_text()); clip=Clip(str(LOGS/meta['clip'])); frame=int(meta['frame'])
    rgb=np.stack([resize_image(clip.image_path(frame,c)) for c in range(6)]).astype('float32')
    lidar=clip.range_image(frame).astype('float32')*(clip.lidar['range']/65535.)/100.
    lidar=F.interpolate(torch.from_numpy(lidar)[None,None],(48,64),mode='bilinear',align_corners=False)[0,0].numpy()[None].astype('float32')
    can=clip.idx['frames'][frame]['can']; can=np.asarray([can['speed']/20.,can['yawRate']],np.float32)
    return dict(rgb=torch.from_numpy(rgb),lidar=torch.from_numpy(lidar),can=torch.from_numpy(can),
                scene=torch.from_numpy(scene_vector(meta)),meta=dict(clip=meta['clip'],frame=frame,source=meta_path.name))


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--scenes',type=Path,default=SCENE_ROOT); ap.add_argument('--out',type=Path,required=True); a=ap.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    idx=json.loads((a.scenes/'index.json').read_text()); groups={'train':[],'validation':[],'test':[]}
    for row in idx['scenes']:
        # Whole clips remain isolated between splits.
        split='train' if row['clip']=='tr-10206-town' else 'validation' if row['clip']=='tr-10207-city' else 'test'
        meta=a.scenes/row['file']; rec=make_record(meta); path=a.out/f'{split}-{row["clip"]}-f{row["frame"]:03d}.pt'; torch.save(rec,path); groups[split].append(dict(file=path.name,**rec['meta']))
    (a.out/'index.json').write_text(json.dumps(dict(version='scene-student-cache-v1',state_dim=STATE_DIM,body_slots=BODY_SLOTS,roof_slots=ROOF_SLOTS,building_slots=BUILDING_SLOTS,**groups),indent=2)); print({k:len(v) for k,v in groups.items()},'state_dim',STATE_DIM)


if __name__=='__main__':main()
