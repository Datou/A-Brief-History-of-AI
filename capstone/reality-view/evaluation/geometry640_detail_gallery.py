"""Review native renders with an aligned, draggable image comparison."""
import json
from geometry640_sensors import WORK


def main():
    root=WORK/'detail'
    data=json.loads((root/'metrics.json').read_text())
    page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Reality View · 车身、屋顶与相机纹理</title>
<style>
*{box-sizing:border-box}body{background:#101820;color:#e4ecf1;font:15px/1.6 "Microsoft YaHei",sans-serif;
max-width:1340px;margin:auto;padding:20px 16px 50px}
h1{font-size:23px;font-weight:600;margin:0}p,footer{color:#b1c4d1;margin:6px 0 16px}
nav{display:flex;flex-wrap:wrap;align-items:center;gap:10px}
select,button{border:1px solid #466074;font:inherit;color:white;background:#1d2a38;
border-radius:6px;padding:6px 10px;cursor:pointer}button:hover{background:#344d65}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,510px),1fr));gap:16px}
figure{margin:0;max-width:640px;position:relative}figcaption{display:flex;justify-content:space-between;margin:6px 0}
img{display:block;width:100%;height:auto;aspect-ratio:16/9}
strong{color:#69dfc1}small{color:#b2c4d1}#info{margin:12px 0}a{color:#89d7ff}
#overlay{position:absolute;bottom:0;left:0;pointer-events:none;clip-path:inset(0 0 0 100%)}
input{accent-color:#69dfc1;width:170px;vertical-align:middle}footer{margin-top:24px}
</style>
<h1>Reality View　车身轮廓、屋顶与实测纹理</h1>
<p>640 × 360 当前帧 · 同一虚拟机位 · 自车隐藏 · 点击图片查看原文件</p>
<nav><button id="prev">←</button><select aria-label="视角" id="pick"></select>
<button id="next">→</button><span id="num"></span>
<label>左上图叠加 <select id="which"><option value="truth">真值</option><option value="previous">上版</option>
<option value="untextured">关闭纹理映射</option></select>
<input type="range" min="0" max="100" value="0" id="slide"></label></nav>
<div id="info"></div><main></main>
<footer>灰度图越亮，纹理混合权重越高。实测取样与左右镜像推断分别显示。黑色代表未使用对应的新增纹理，不代表完全没有传感器信息。
建筑高处按真值高度超过 4.5 米统计，包含高墙。轮廓按汽车与摩托车合计。
<a href="metrics.json">逐帧指标</a>　<a href="../reference/visibility.json">遮挡审核</a></footer>
<script>
const rows=DATA, el=id=>document.getElementById(id),pick=el('pick'),main=document.querySelector('main');
const pct=x=>x==null?'—':(x*100).toFixed(1)+'%';
for(let r of rows)pick.add(new Option(r.clip+'　f'+Number(r.frame)+'　'+r.yaw+'°',r.path));
function src(r,id){return id==='truth'?r.reference:id==='previous'?'../results/'+r.path+'/reconstructed.png':r.path+'/'+id+'.png'}
function overlay(){
 const img=el('overlay');img.src=src(rows[pick.selectedIndex],el('which').value);
 img.style.clipPath='inset(0 0 0 '+(100-el('slide').value)+'%)'
}
function show(i){
 i=(i+rows.length)%rows.length;pick.selectedIndex=i;let r=rows[i],m=r.metrics.reconstructed,b=r.metrics.previous;
 location.hash=r.path; el('num').textContent=(i+1)+' / '+rows.length;
 el('info').textContent='轮廓 IoU　'+pct(b.iou)+' → '+pct(m.iou)+'　　 建筑高处深度命中　'+pct(b.high_depth)
 +' → '+pct(m.high_depth)+'　　 车辆 RGB L1　'+b.body_rgb.toFixed(4)+' → '+m.body_rgb.toFixed(4)
 +(r.inside?'　·　机位可能在建筑内部':'');
 main.replaceChildren();
 for(let [id,title] of [['reconstructed','新版 · 六路相机、LiDAR 和 CAN'],['truth','同机位仿真真值'],
 ['previous','上版 · 参数化车身与墙体'],['untextured','新版 · 关闭新增纹理映射'],
 ['weights','实测相机纹理权重'],['mirrored','车侧镜像推断权重'],['shape','仅优化车型']]){
 let f=document.createElement('figure'),s=src(r,id);
 let err=r.metrics[id]?'RGB L1　'+r.metrics[id].rgb.toFixed(5):'';
 f.innerHTML='<figcaption><strong>'+title+'</strong><small>'+err+'</small></figcaption><a href="'+s+'"><img width="640" height="360" alt="'+title+'" src="'+s+'"></a>';
 if(id==='reconstructed')f.insertAdjacentHTML('beforeend','<img id="overlay" alt="对照叠图">');
 main.append(f)}
 overlay()
}
pick.onchange=()=>show(pick.selectedIndex);el('slide').oninput=overlay;el('which').onchange=overlay;
el('next').onclick=()=>show(pick.selectedIndex+1);el('prev').onclick=()=>show(pick.selectedIndex-1);
document.onkeydown=e=>{if(['INPUT','SELECT'].includes(e.target.tagName))return;if(e.key==='ArrowLeft')show(pick.selectedIndex-1);
if(e.key==='ArrowRight')show(pick.selectedIndex+1)};
onhashchange=()=>{let i=rows.findIndex(r=>r.path===location.hash.slice(1));if(i>=0&&i!==pick.selectedIndex)show(i)};
show(Math.max(0,rows.findIndex(r=>r.path===(location.hash.slice(1)||'tr-10207-city-f25-yaw-45'))));
</script></html>"""
    (root/'index.html').write_text(page.replace('DATA',json.dumps(data['records'])),encoding='utf8')


if __name__=='__main__':
    main()
