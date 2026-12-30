"""Evaluate the causal geometry student and smoke-test its Painter adapter."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'evaluation'))
from train_geometry_student import GeometryStudent, load_records, batch


@torch.no_grad()
def evaluate(model, records, device):
    model.eval(); rgb=[]; depth=[]; owner=[]
    for start in range(0, len(records), 4):
        x=batch(records, range(start, min(start+4, len(records))), device)
        pred=model(*x[:4]); trgb,tdepth,towner,conf=x[4:]
        rgb.append(float((pred['rgb']-trgb).abs().mean()))
        depth.append(float(((pred['depth']-tdepth).abs()*conf[:,None]).sum() /
                          conf.sum().clamp_min(1)))
        owner.append(float((pred['owner'].argmax(1)==towner).float().mean()))
    return dict(rgb=float(np.mean(rgb)), depth=float(np.mean(depth)), owner=float(np.mean(owner)))


def save_preview(record, pred, out):
    panels=[]
    rgb=record['target_rgb'].permute(1,2,0).numpy()
    pr=pred['rgb'][0].permute(1,2,0).cpu().numpy()
    conf=pred['confidence'][0,0].cpu().numpy()
    owner=pred['owner'][0].argmax(0).cpu().numpy()
    owner_rgb=np.zeros((*owner.shape,3),np.uint8)
    palette=np.array([[40,40,40],[50,180,80],[230,80,50],[220,180,50],
                      [180,80,220],[50,180,220],[200,200,200],[100,150,220],
                      [220,150,80],[120,120,120]],np.uint8)
    owner_rgb[:]=palette[owner.clip(0,9)]
    for arr,title in [(rgb,'teacher RGB'),(pr,'student RGB'),(conf[...,None].repeat(3,2),'confidence'),(owner_rgb/255.,'owner')]:
        im=Image.fromarray(np.uint8(np.clip(arr,0,1)*255)).resize((320,180))
        canvas=Image.new('RGB',(320,205),'white'); canvas.paste(im,(0,25)); ImageDraw.Draw(canvas).text((6,6),title,fill='black'); panels.append(canvas)
    sheet=Image.new('RGB',(640,410),'white')
    for i,p in enumerate(panels): sheet.paste(p,((i%2)*320,(i//2)*205))
    sheet.save(out)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--cache',type=Path,required=True)
    ap.add_argument('--checkpoint',type=Path,required=True); ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args(); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ck=torch.load(a.checkpoint,map_location=device,weights_only=False); model=GeometryStudent().to(device); model.load_state_dict(ck['model']); model.eval()
    val=load_records(a.cache,'validation'); test=load_records(a.cache,'test')
    metrics={'validation':evaluate(model,val,device),'test_novel':evaluate(model,test,device),'checkpoint_step':ck.get('step')}
    x=batch(test,[0],device)
    for _ in range(10): model(*x[:4])
    if device.type=='cuda': torch.cuda.synchronize()
    n=100; t=time.perf_counter()
    for _ in range(n): model(*x[:4])
    if device.type=='cuda': torch.cuda.synchronize()
    metrics['latency_ms_batch1']=1000*(time.perf_counter()-t)/n
    with torch.no_grad(): pred=model(*x[:4])
    a.out.mkdir(parents=True,exist_ok=True); (a.out/'metrics.json').write_text(json.dumps(metrics,indent=2)); save_preview(test[0],pred,a.out/'student_preview.png')
    print(json.dumps(metrics,indent=2))


if __name__=='__main__': main()
