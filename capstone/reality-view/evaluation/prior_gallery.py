"""Local comparison viewer. Reads the raw 640x360 images without resampling them."""
import json
from collections import Counter
import numpy as np
from prior_split import BASE,TEST,FRAMES
from geometry640_score import counts,read,scores


def parking():
    root=BASE/'parking'
    checks=json.loads((root/'visibility.json').read_text())
    assert {(r['clip'],int(r['frame'])) for r in checks}=={(n,t) for n in TEST for t in FRAMES}
    agg=Counter()
    rows=[]
    for r in checks:
        name,stem=r['clip'],r['frame']
        folder=root/name/str(int(stem))
        d=root/'reference'/name/'top'
        truth=d/f'truth-{stem}.png'
        z=read(d/f'depth-{stem}.png')
        with np.load(folder/'learned.npz') as data:
            c=counts(read(folder/'learned.png'),read(truth),read(d/f'visible-{stem}.png')[:,:,0],
                     z[:,:,0]*2.56+z[:,:,1]*.01,dict(data))
        agg.update(c)
        rows.append(dict(**r,accepted=r['clear'],base=folder.relative_to(BASE).as_posix(),
                         truth=truth.relative_to(BASE).as_posix(),metrics=dict(learned=scores(c))))
    result=dict(summary=scores(agg),records=rows)
    (root/'metrics.json').write_text(json.dumps(result,indent=2))
    print(len(rows),sum(r['accepted'] for r in rows),result['summary'])
    return rows


PAGE="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>新路段重建对照</title>
<style>
*{box-sizing:border-box}body{margin:3% auto;padding:0 16px;max-width:1332px;background:#10171b;color:#eaf1f4;font:16px/1.6 system-ui}
h1{font-size:27px;margin:6px 0}p,small{color:#adc1cc}header,nav,section{display:flex;align-items:center;flex-wrap:wrap;gap:10px}
header{justify-content:space-between}b{color:#7fdec7;font-weight:600}select,button{background:#1f3039;border:1px solid #415966;color:inherit;padding:9px 12px;font:inherit;border-radius:6px;cursor:pointer;max-width:100%}
button:hover{background:#365464}article{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(510px,100%),1fr));gap:16px;margin:20px 0}
figure{margin:0}img{display:block;width:100%;max-width:640px;height:auto;aspect-ratio:16/9}
figcaption{margin:5px 0}section{gap:24px;padding:12px 0;border-block:1px solid #365464}
span{font-variant-numeric:tabular-nums}small{display:block;margin-top:16px}a{color:inherit}
</style>
<header><h1>新路段重建对照</h1><b>640 × 360　·　RGB / LiDAR / CAN</b></header>
<p>尾追与斜视共 36 组，28 组通过遮挡检查。另有 12 组低速俯视，单独计分。画面均隐藏自车。</p>
<nav><select id="mode" aria-label="视角"><option>通过检查</option><option>全部常规视角</option><option>低速俯视</option></select>
<select id="sample" aria-label="路段与帧"></select><button id="prev">← 上一组</button><button id="next">下一组 →</button>
<select id="variant" aria-label="方法"><option value="learned">车身和建筑都学习</option><option value="vehicle">只学习车身</option><option value="roof">只学习建筑</option><option value="rules">原规则</option></select></nav>
<article><figure><figcaption id="name"></figcaption><a target="_blank"><img id="pred" alt="重建"></a></figure>
<figure><figcaption>同帧仿真真值</figcaption><a target="_blank"><img id="truth" alt="真值"></a></figure></article>
<section id="stats"></section><small id="note"></small><small>点击图片打开原图。左右方向键切换样本，按住空格可在左图位置查看真值。误差越低越好，轮廓交并比和深度命中率越高越好。</small>
<script>
const rows=DATA, el=id=>document.getElementById(id), mode=el('mode'), sample=el('sample'), variant=el('variant')
let list,src
function draw(){
 const r=list[sample.selectedIndex], k=variant.value, s=r.metrics[k]
 src=r.base+'/'+k+'.png'
 el('name').textContent=variant.selectedOptions[0].textContent+' · '+(sample.selectedIndex+1)+' / '+list.length
 for(let [id,path] of [['pred',src],['truth',r.truth]]){
    el(id).src=path
    el(id).parentNode.href=path
 }
 const pct=x=>x==null?'—':(100*x).toFixed(2)+'%'
 el('stats').innerHTML=[['整图 RGB 误差',s.rgb.toFixed(5)],['车辆轮廓 IoU',pct(s.iou)],['车辆深度命中',pct(s.body_depth)],['建筑深度命中',pct(s.building_depth)]].map(([a,b])=>'<span>'+a+'　<b>'+b+'</b></span>').join('')
 el('note').textContent=r.yaw==='top'?'俯视机位高 21 米，车头朝上。样本是道路慢行，未模拟入库。':(r.accepted?'计入主评测':'遮挡超限，未计入主评测')+'。双模型画面中，学习生成的车身占 '+r.pixels[0]+' 像素，屋面占 '+r.pixels[1]+' 像素。'
}
function reset(){
 const top=mode.selectedIndex===2
 list=rows.filter(r=>(r.yaw==='top')===top && (mode.selectedIndex!==0||r.accepted))
 if(top)variant.value='learned'
 variant.disabled=top
 sample.replaceChildren(...list.map(r=>new Option(r.clip.slice(6)+' · 第 '+Number(r.frame)+' 帧 · '+(top?'俯视':r.yaw+'°'))))
 draw()
}
function step(d){sample.selectedIndex=(sample.selectedIndex+list.length+d)%list.length;draw()}
el('next').onclick=()=>step(1)
el('prev').onclick=()=>step(-1)
mode.onchange=reset
sample.onchange=variant.onchange=draw
window.onkeydown=e=>{
 if(e.target.tagName==='SELECT')return
 if(e.key==='ArrowRight')step(1)
 if(e.key==='ArrowLeft')step(-1)
 if(e.code==='Space'){e.preventDefault();el('pred').src=el('truth').src}
}
window.onkeyup=e=>{if(e.code==='Space')el('pred').src=src}
window.onblur=()=>el('pred').src=src
reset()
</script></html>"""


if __name__=='__main__':
    rows=json.loads((BASE/'metrics.json').read_text())['records']
    for r in rows:
        r['base']='results/'+r['path']
    rows+=parking()
    (BASE/'index.html').write_text(PAGE.replace('DATA',json.dumps(rows)),encoding='utf-8')
