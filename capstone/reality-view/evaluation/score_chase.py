"""Score paired native-resolution renders; no alignment/colour fitting/filtering."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter


def ssim_map(a,b):
    # Wang SSIM: Gaussian sigma 1.5, population covariance, data range 1.
    smooth=lambda x:gaussian_filter(x,sigma=(1.5,1.5,0),truncate=3.5)
    x,y=smooth(a),smooth(b);vx=smooth(a*a)-x*x;vy=smooth(b*b)-y*y;cov=smooth(a*b)-x*y
    return (((2*x*y+.01**2)*(2*cov+.03**2))/((x*x+y*y+.01**2)*(vx+vy+.03**2))).mean(-1)


def metrics(a,b,classes):
    error=abs(a-b).mean(-1);mse=((a-b)**2).mean();ssim=ssim_map(a,b)
    values=dict(rgb_l1=float(error.mean()),psnr_db=float(-10*np.log10(max(mse,1e-12))),ssim=float(ssim[5:-5,5:-5].mean()))
    for cls,name in ((1,'ground'),(2,'vehicle'),(3,'motorcycle'),(4,'pedestrian')):
        mask=classes==cls
        values[name+'_pixels']=int(mask.sum())
        if mask.any():values[name+'_rgb_l1']=float(error[mask].mean())
    markings=(classes==1)&(a.min(-1)>.72)&((a.max(-1)-a.min(-1))<.08)
    values['marking_proxy_pixels']=int(markings.sum())
    if markings.any():values['marking_proxy_l1']=float(error[markings].mean())
    return values


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);args=ap.parse_args();out=Path(args.out)
    plan=json.loads((out/'replay-plan.json').read_text(encoding='utf8'));render=json.loads((out/'render-checks.json').read_text())
    load=lambda p:np.asarray(Image.open(p).convert('RGB')).astype(np.float64)/255
    source=[];rows=[];comparison=[];errors=[]
    def panel(images,labels):
        canvas=Image.new('RGB',(640*len(images),388),'#20252b');draw=ImageDraw.Draw(canvas)
        for k,(im,label) in enumerate(zip(images,labels)):
            canvas.paste(Image.fromarray((im.clip(0,1)*255).round().astype(np.uint8)),(640*k,28));draw.text((640*k+10,8),label,fill='white')
        return canvas
    for item in plan['frames']:
        f=item['frame'];stem=f'{f:05d}'
        for cam in range(6):
            original=load(Path(plan['source_dir'])/f'images/{stem}_c{cam}.jpg');replay=load(out/f'source-{stem}-c{cam}.jpg')
            source.append(dict(frame=f,camera=cam,**metrics(original,replay,np.zeros(original.shape[:2],np.uint8))))
        truth=load(out/f'truth-{stem}.png');classes=np.asarray(Image.open(out/f'classes-{stem}.png'))[:,:,0]
        predictions={}
        for name in ('pilot500','latest','pilot500-coarse','latest-coarse'):
            prediction=load(out/f'{name}-{stem}.png');assert prediction.shape==truth.shape
            predictions[name]=prediction;rows.append(dict(frame=f,model=name,metrics=metrics(truth,prediction,classes)))
        comparison.append(panel([truth,predictions['pilot500'],predictions['latest']],['3D reference (same time/camera)','Painter: correction step 500','Painter: final checkpoint']))
        error=abs(truth-predictions['latest']).mean(-1)/.3
        heat=np.stack([np.clip(3*error,0,1),np.clip(3*error-1,0,1),np.clip(3*error-2,0,1)],-1)
        errors.append(panel([truth,predictions['latest-coarse'],predictions['latest'],heat],['3D reference','Gaussian reconstruction: final','Painter: final','Absolute RGB error: black=0, white>=0.3']))
    source_mae=float(np.mean([r['rgb_l1'] for r in source]));source_worst=max(r['rgb_l1'] for r in source)
    # Refuse to publish a model score against an obviously different scene.
    if source_worst>.01:raise ValueError(f'Replay fails source RGB agreement gate: max MAE {source_worst:.5f}')
    summary={}
    for name in ('pilot500','latest','pilot500-coarse','latest-coarse'):
        group=[r['metrics'] for r in rows if r['model']==name];keys=sorted(set().union(*(r.keys() for r in group)))
        summary[name]={k:float(np.mean([r[k] for r in group if k in r])) for k in keys}
    duration=round((plan['frames'][1]['t']-plan['frames'][0]['t'])*1000)
    for name,images in [('comparison',comparison),('error-panels',errors)]:
        images[0].save(out/f'{name}.gif',save_all=True,append_images=images[1:],duration=duration,loop=0)
        images[0].save(out/f'{name}.png')
    result=dict(evaluation_only=True,paired_frames=len(plan['frames']),source_rgb_check=dict(mean_l1=source_mae,max_l1=source_worst,
        mean_psnr_db=float(np.mean([r['psnr_db'] for r in source])),gate_passed=True,per_camera=source),
        camera_checks=render['checks'],models=plan['models'],summary=summary,per_frame=rows,
        caveats=['Audit restores actors within logged 80m range; full-scene asset appearance is checked by all six source cameras.',
            'Replay is close but not pixel-identical; source RGB mismatch is reported separately.',
            'Ego car hidden in scored reference to match reconstruction. Ego-visible reference also saved.',
            'Marking proxy = bright achromatic pixels on reference near-zero-height ground; includes crosswalks, not a learned semantic mask.',
            'Only four paired frames of one scene; use replay-plan split to distinguish validation from training diagnostics; not whole-dataset accuracy or percent accuracy.'])
    (out/'scores.json').write_text(json.dumps(result,indent=2))
    frames=[x['frame'] for x in plan['frames']]
    lines=['# 同时刻、同相机3D渲染对照','',f'片段 `{plan["clip"]}`，划分`{plan.get("split","validation")}`，输入锚点{plan["anchor"]}，预测帧{frames}，640×360。仿真审计只进入验收，不进入模型输入或训练。',
        '',f'车载RGB回放核对：24张平均L1={source_mae:.5f}、最差={source_worst:.5f}；不是逐像素完全相同。相机外参/内参数值核对通过。',
        '', '| 输出 | PSNR ↑ | SSIM ↑ | RGB L1 ↓ | 车辆 L1 ↓ | 行人 L1 ↓ | 标线代理 L1 ↓ |','|---|---:|---:|---:|---:|---:|---:|']
    for name in ('pilot500','latest','pilot500-coarse','latest-coarse'):
        r=summary[name]
        values=[f'{r[k]:.4f}' if k in r else '—' for k in ('vehicle_rgb_l1','pedestrian_rgb_l1','marking_proxy_l1')]
        lines.append(f'| {name} | {r["psnr_db"]:.2f} | {r["ssim"]:.3f} | {r["rgb_l1"]:.4f} | '+ ' | '.join(values)+' |')
    lines+=['','![3D真值、500步及最终生成对照](comparison.gif)','','![真值、高斯、生成和误差](error-panels.png)',
        '', '分数来自原始PNG，不对GIF调色板图评分；没有图像配准、缩放拟合、调色或去噪后处理。相机使用模型因果预测的同一世界位姿，因此真实未来自车位姿没有反向泄漏给模型。',
        '', '本车在计分真值中隐藏；另存`truth-with-ego-*.png`。交通主体使用真实网格可见性掩码，地面掩码含草地；标线为地面亮白像素代理，含斑马线。无像素的类别不计分，少量像素不能证明一类普遍准确。审计仅记录80m内主体，更远动态对象和回放底噪须单列；此处不能概括全数据准确率，也不将PSNR/SSIM包装成“准确率百分比”。',
        '', '## 人工审查', '', '1. `export_chase.py`：先导出固定权重预测，之后才读取审计状态；确认原日志逐张图像哈希一致。',
        '2. `render_reference.mjs`：原始主体姿态回放、OpenCV/Three相机轴转换和内外参数值断言、同一色彩管线、网格可见性掩码。',
        '3. `score_chase.py`：回放RGB门槛、原分辨率逐像素分数、SSIM定义、类别和标线代理的局限。']
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf8');print(json.dumps(dict(source_rgb_check=result['source_rgb_check']|{'per_camera':'scores.json'},summary=summary),indent=2))


if __name__=='__main__':main()
