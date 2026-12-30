"""Render arbitrary camera poses from a predicted SceneStudent state."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'evaluation'),str(ROOT/'unified')]
from train_scene_student import SceneStudent,load,batch
from geometry640_scene import View
from geometry640_vehicles import add_bodies
from geometry640_facades import draw_envelopes
from geometry640_roofs import roof_mesh

WORK=Path.home()/'.codex/data/reality-geometry640-20261227'
BODY_DIM=21; ROOF_DIM=16; BUILDING_DIM=12; BODY_SLOTS=12; ROOF_SLOTS=12; BUILDING_SLOTS=12

def decode_state(v):
    v=np.asarray(v,np.float32); bodies=[]; roofs=[]; buildings=[]
    for i in range(BODY_SLOTS):
        x=v[i*BODY_DIM:(i+1)*BODY_DIM]
        if x[0]<.5: continue
        axis=x[4:6]; axis=axis/max(np.linalg.norm(axis),1e-6); T=np.eye(4,dtype=np.float32); T[:2,0]=axis; T[:2,1]=[-axis[1],axis[0]]; T[:3,3]=x[1:4]*50
        b=dict(id=i,T=T,size=x[6:9]*10,color=x[9:12]*255,cabin=x[12:14],bike=bool(x[14]>.5),shape=('saloon','crossover','long','bus','square','bike')[int(np.argmax(x[15:21]))],glass=[20,30,39]); bodies.append(b)
    base=BODY_SLOTS*BODY_DIM
    for i in range(ROOF_SLOTS):
        x=v[base+i*ROOF_DIM:base+(i+1)*ROOF_DIM]
        if x[0]<.5:continue
        roofs.append(dict(x=float(x[1]*50),far=float(x[2]*50),lo=float(x[3]*50),hi=float(x[4]*50),eave=float(x[5]*20),rise=float(x[6]*20),shed=bool(x[7]>.5),wall=x[8:11]*255,top=x[11:14]*255,sign=1 if x[14]>=0 else -1,support=float(x[15]*3000)))
    base+=ROOF_SLOTS*ROOF_DIM
    for i in range(BUILDING_SLOTS):
        x=v[base+i*BUILDING_DIM:base+(i+1)*BUILDING_DIM]
        if x[0]<.5:continue
        buildings.append([x[1:3]*50,x[3:5]*50,float(x[5]*20),x[6:9]*255,x[9:12]*255])
    return bodies,roofs,buildings

def render_state(state,yaw):
    bodies,roofs,blocks=decode_state(state); view=View(WORK,float(yaw)); view.image[:]=np.array([185,207,215],np.uint8)
    z=view.rays[...,2]; ground=z<-.001; depth=(view.origin[2]-.06)/np.maximum(-z,.001); view.image[ground]=np.array([83,88,100],np.uint8); view.z[ground]=depth[ground]; view.owner[ground]=1
    draw_envelopes(view,blocks)
    if roofs: roof_mesh(view,roofs)
    add_bodies(view,bodies)
    return view.image.copy(),view.z.copy(),view.owner.copy()

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--cache',type=Path,required=True); ap.add_argument('--checkpoint',type=Path,required=True); ap.add_argument('--out',type=Path,required=True); ap.add_argument('--split',default='test'); a=ap.parse_args()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); rows=load(a.cache,a.split); ck=torch.load(a.checkpoint,map_location=device,weights_only=False); model=SceneStudent(ck['config']['state_dim']).to(device); model.load_state_dict(ck['model']); model.eval(); x=batch(rows[:1],device)
    with torch.no_grad():
        for _ in range(10): model(*x[:3])
        if device.type=='cuda':torch.cuda.synchronize()
        t=time.perf_counter(); pred=model(*x[:3]);
        if device.type=='cuda':torch.cuda.synchronize()
        encode_ms=(time.perf_counter()-t)*1000
    state=pred[0].detach().cpu().numpy(); target=x[3][0].detach().cpu().numpy(); a.out.mkdir(parents=True,exist_ok=True); panels=[]; yaw_list=[-60,-30,0,30,60]
    for yaw in yaw_list:
        im,_,_=render_state(state,yaw); p=Image.fromarray(im).resize((320,180)); c=Image.new('RGB',(320,208),'white'); c.paste(p,(0,28)); ImageDraw.Draw(c).text((8,8),f'SceneStudent yaw {yaw:+d}°',fill='black'); panels.append(c); p.save(a.out/f'student-yaw{yaw:+d}.png')
    sheet=Image.new('RGB',(960,416),'white')
    for i,p in enumerate(panels):sheet.paste(p,((i%3)*320,(i//3)*208))
    sheet.save(a.out/'student_arbitrary_yaw.png')
    metrics=dict(split=a.split,scene=rows[0]['meta'],scene_state_l1=float(np.abs(state-target).mean()),scene_student_ms=encode_ms,yaws=yaw_list,render_shape=[360,640],pytorch_device=str(device),painter=False); (a.out/'metrics.json').write_text(json.dumps(metrics,indent=2)); print(json.dumps(metrics,indent=2))

if __name__=='__main__':main()
