"""Compare paired images and inspect the largest local error without editing PNGs."""
import json
import os
import base64
from pathlib import Path
from gap_audit import ROOT

PAGE="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>640 × 360 · 误差检查</title>
<style>
*{box-sizing:border-box}body{max-width:1340px;margin:3vh auto;background:#10181c;color:#ecf2f4;padding:16px;font:16px/1.55 system-ui}
header,nav,section{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header{justify-content:space-between}h1{margin:0;font-size:26px}strong{color:#78e5bf}
p,small{color:#b7c7ce}section{padding:14px 0;border-block:1px solid #36464e;gap:24px}
button,select{border-radius:6px;color:inherit;font:inherit;background:#1b2c34;border:1px solid #415861;padding:8px;max-width:100%;cursor:pointer}
button:hover,select:hover{background:#274654}article{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(520px,100%),1fr));gap:16px;margin:15px 0}
canvas,img{display:block;width:100%;max-width:640px;aspect-ratio:16/9}a{color:inherit}small{display:block;margin-top:18px}
label{cursor:pointer}input{accent-color:#6fdcba}figcaption{margin-bottom:7px}figure{margin:0}
</style>
<header><h1>重建误差检查</h1><strong>640 × 360　·　同帧同机位</strong></header>
<p>HOLDRESULT　四路初测中，冻结模型在 34/41 张上降低了整图误差。开发集参与训练，单独列出。</p>
<nav><select id="set" aria-label="评测范围"><option>三路复测 · 通过检查</option><option>三路复测 · 全部 18 张</option><option>四路初测 · 41 张</option><option>四路初测 · 冻结模型退步</option><option>四路初测 · 全部 48 张</option><option>开发集 · 28 张</option></select>
<select id="frame" aria-label="机位"></select><button id="last">←</button><button id="next">→</button>
<select id="method" aria-label="方案"><option value="vehicle">原重建</option><option value="filled">仅补几何</option><option value="repair">冻结模型</option><option value="fallback">整面补墙试验</option><option value="upper" selected>冻结模型 + 分段补墙</option></select>
<label><input type="checkbox" id="heat">误差热图</label><label><input type="checkbox" id="box" checked>最大误差区</label>
</nav>
<article><figure><figcaption id="title"></figcaption><a id="open" target="_blank"><canvas width="640" height="360" id="display"></canvas></a></figure>
<figure><figcaption>同帧仿真真值</figcaption><a target="_blank" id="ref"><img id="truth" alt="当前机位真值"></a></figure></article>
<section id="scores"></section>
<small>青框标出原重建中平均误差最高的 96 × 96 区域，切换方案时位置不变。热图由暗到亮表示绝对误差从低到高。点击画面可打开无标记原图。长按空格查看原重建。</small>
<p id="note"></p>
<script>
const all=DATA, images=IMAGES, $=id=>document.getElementById(id), method=$('method'), sample=$('frame')
const ctx=$('display').getContext('2d',{willReadFrequently:true})
let rows,serial=0
function err(a,b){
 const e=new Float32Array(640*360)
 for(let i=0,j=0;i<e.length;i++,j+=4)e[i]=(Math.abs(a[j]-b[j])+Math.abs(a[j+1]-b[j+1])+Math.abs(a[j+2]-b[j+2]))/765
 return e
}
function worst(e){
 let s=new Float64Array(641*361),max=-1,bx=0,by=0
 for(let y=1;y<=360;y++)for(let x=1;x<=640;x++){
 const i=y*641+x
 s[i]=s[i-1]+s[i-641]-s[i-642]+e[(y-1)*640+x-1]
 if(y>=96&&x>=96){
 let v=s[i]-s[i-96]-s[i-96*641]+s[i-96*642]
 if(v>max){max=v;bx=x-96;by=y-96}
 }}
 return [bx,by,max/9216]
}
async function draw(old=false){
 const token=++serial,r=rows[sample.selectedIndex],k=old?'vehicle':method.value
 const [base,img,truth]=await Promise.all([r.src.vehicle,r.src[k],r.truth].map(async src=>{let im=new Image();im.src=images[src];await im.decode();return im}))
 if(token!==serial)return
 $('truth').src=truth.src;$('ref').href=r.truth;$('open').href=r.src[k]
 const pixels=im=>{ctx.drawImage(im,0,0);return ctx.getImageData(0,0,640,360)}
 const gt=pixels(truth).data,[x,y,v]=worst(err(pixels(base).data,gt)),data=pixels(img),e=err(data.data,gt)
 let now=0
 for(let i=y;i<y+96;i++)for(let j=x;j<x+96;j++)now+=e[i*640+j]/9216
 if($('heat').checked){
 for(let i=0;i<e.length;i++){
 let v=Math.min(1,e[i]*2.6)
 data.data[4*i]=Math.min(255,500*v);data.data[4*i+1]=Math.max(0,410*v-160);data.data[4*i+2]=35+60*v
 }
 ctx.putImageData(data,0,0)}
 if($('box').checked){ctx.strokeStyle='#24ffeb';ctx.lineWidth=2;ctx.strokeRect(x+1,y+1,94,94)}
 $('title').textContent=(old?'原重建':method.selectedOptions[0].textContent)+'　'+(sample.selectedIndex+1)+' / '+rows.length
 const m=r.metrics[k],b=r.metrics.vehicle
 $('scores').innerHTML=[['整图误差',b.rgb,m.rgb],['框内误差',v,now],['建筑误差',b.building_rgb,m.building_rgb],['建筑深度命中率',b.building_depth,m.building_depth]].map(([label,a,z],i)=>{let f=n=>n==null?'—':i===3?(100*n).toFixed(1)+'%':n.toFixed(5);return '<span>'+label+'　'+f(a)+' → <strong>'+f(z)+'</strong></span>'}).join('')
 $('note').textContent=(!r.accepted?'遮挡超限，未计入主评测。':r.dev?'开发集，参与图像修正训练。':r.hold?'三路复测。模型和分段补墙算法均已冻结。':'四路初测。分段补墙是在查看这批结果后开发的。')+(k==='fallback'?'整面补墙可能覆盖退台。':'')
}
function reset(){
 const m=$('set').selectedIndex
 rows=all.filter(r=>m<2?r.hold&&(m===1||r.accepted):m===5?r.dev&&r.accepted:!r.dev&&!r.hold&&(m===4||r.accepted&&(m!==3||r.metrics.repair.rgb>r.metrics.vehicle.rgb)))
 rows.sort((a,b)=>b.metrics.vehicle.worst_patch-a.metrics.vehicle.worst_patch)
 for(let o of method.options)o.disabled=!(o.value in rows[0].src)
 if(method.selectedOptions[0].disabled)method.value='repair'
 if(m===3)method.value='repair'
 sample.replaceChildren(...rows.map(r=>new Option(r.path)))
 draw()
}
function move(d){sample.selectedIndex=(sample.selectedIndex+d+rows.length)%rows.length;draw()}
for(let item of [method,sample,$('heat'),$('box')])item.onchange=()=>draw()
$('set').onchange=reset;$('last').onclick=()=>move(-1);$('next').onclick=()=>move(1)
window.onkeydown=e=>{if(e.target.tagName==='SELECT')return
 if(e.key==='ArrowRight')move(1)
 if(e.key==='ArrowLeft')move(-1)
 if(e.code==='Space'){e.preventDefault();if(!e.repeat)draw(true)}}
window.onkeyup=e=>{if(e.code==='Space')draw()}
reset()
</script></html>"""


def rel(path):
    return Path(os.path.relpath(path,ROOT)).as_posix()


if __name__=='__main__':
    rows=[]
    check=json.loads((ROOT/'hold_metrics.json').read_text())
    result=f"三路复测共有 {check['accepted']} 张通过遮挡检查，分段补墙版与原重建相比有 {check['wins']['vehicle_upper'][0]} 张误差下降。"
    for file in ['hold_metrics.json','metrics.json','dev_metrics.json']:
        dev=file=='dev_metrics.json'
        for r in json.loads((ROOT/file).read_text())['records']:
            r['hold']=file=='hold_metrics.json'
            r['dev']=dev
            r['truth']=rel(r['truth'])
            r['src']={l:rel((Path(r['base']) if l=='vehicle' else ROOT/'results'/r['path'])/(l+'.png'))
                      for l in r['metrics']}
            del r['base']
            rows.append(r)
    files={p for r in rows for p in [r['truth'],*r['src'].values()]}
    encoded={p:'data:image/png;base64,'+base64.b64encode((ROOT/p).read_bytes()).decode() for p in files}
    (ROOT/'index.html').write_text(PAGE.replace('HOLDRESULT',result).replace('DATA',json.dumps(rows)).replace('IMAGES',json.dumps(encoded)),encoding='utf-8')
