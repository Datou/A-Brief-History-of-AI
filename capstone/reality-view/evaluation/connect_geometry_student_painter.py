"""Connect a trained geometry student to the existing Painter checkpoint.

This is an adapter smoke test.  The Painter checkpoint remains unchanged and
receives the student's RGB surface through its existing coarse channel.
"""
import argparse, json, sys, time
from pathlib import Path
import torch
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'evaluation'),str(ROOT/'unified')]
from train_geometry_student import GeometryStudent, load_records, batch
from causal_video import Painter, sample, inject_student_geometry


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--student',type=Path,required=True)
    ap.add_argument('--cache',type=Path,required=True); ap.add_argument('--painter',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True); a=ap.parse_args()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    student=GeometryStudent().to(device); student.load_state_dict(torch.load(a.student,map_location=device,weights_only=False)['model']); student.eval()
    rec=load_records(a.cache,'test')[0]; x=batch([rec],[0],device)
    with torch.no_grad(): pred=student(*x[:4])
    # Match the frozen Painter's historical 8-frame, 96x160 condition layout.
    h,w,f=96,160,8
    rgb=torch.nn.functional.interpolate(pred['rgb'],(h,w),mode='bilinear',align_corners=False)
    conf=torch.nn.functional.interpolate(pred['confidence'],(h,w),mode='bilinear',align_corners=False)
    coarse=rgb[:,None].expand(-1,f,-1,-1,-1)
    cond=dict(coarse=coarse, warp=coarse.clone(), mask=conf[:,None].expand(-1,f,-1,-1,-1),
              spatial=torch.zeros(1,6,h,w,device=device), context=torch.zeros(1,302,device=device),
              times=torch.arange(1,f+1,device=device,dtype=rgb.dtype)[None], protected=torch.zeros(1,f,1,h,w,device=device))
    painter_ck=torch.load(a.painter,map_location=device,weights_only=False)
    painter=Painter(context_dim=302,width=int(painter_ck['config']['width'])).to(device)
    painter.load_state_dict(painter_ck['model']); painter.eval()
    # Exercise the production adapter as well as the synthetic smoke condition.
    injected=inject_student_geometry(cond,pred['rgb'],pred['confidence'])
    with torch.no_grad():
        t=time.perf_counter(); result=sample(painter,injected,seed=7,steps=1,residual_weight=.25); elapsed=(time.perf_counter()-t)*1000
    a.out.mkdir(parents=True,exist_ok=True)
    panels=[('student coarse',rgb[0].permute(1,2,0).cpu()),('painter output',result[0,0].permute(1,2,0).cpu())]
    sheet=Image.new('RGB',(w*2,h+24),'white')
    for i,(title,tensor) in enumerate(panels):
        im=Image.fromarray((tensor.clamp(0,1).numpy()*255).astype('uint8')); sheet.paste(im,(i*w,24)); ImageDraw.Draw(sheet).text((i*w+4,5),title,fill='black')
    sheet.save(a.out/'student_painter_smoke.png')
    metrics=dict(device=str(device),painter_checkpoint=str(a.painter),student_checkpoint=str(a.student),
                 coarse_shape=list(injected['coarse'].shape),output_shape=list(result.shape),
                 student_confidence_mean=float(pred['confidence'].mean()),latency_ms=elapsed,
                 finite=bool(torch.isfinite(result).all()))
    (a.out/'adapter_metrics.json').write_text(json.dumps(metrics,indent=2)); print(json.dumps(metrics,indent=2))


if __name__=='__main__': main()
