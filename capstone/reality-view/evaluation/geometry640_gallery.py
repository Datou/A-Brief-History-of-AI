"""Local review of the unscaled native renders and scoring-only reference."""
import json
from geometry640_sensors import WORK


def main():
    out = json.loads((WORK/'metrics.json').read_text())
    data = []
    for r in out['records']:
        p = r['path']
        geom = json.loads((WORK/'results'/p/'geometry.json').read_text())
        r['inside'] = geom['inside_building']
        r['reference'] = f"reference/{r['clip']}/{r['yaw']}/truth-{r['frame']}.png"
        data.append(r)
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Reality View · 几何重建审核</title>
<style>
*{box-sizing:border-box}body{margin:auto;padding:28px 18px 60px;max-width:1340px;color:#eef3f7;
background:#10171d;font:15px/1.6 "Microsoft YaHei",sans-serif}h1{font-size:24px;font-weight:600;margin:0}
p,footer{color:#b2c1cd;margin:8px 0 16px}nav{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
select,button{padding:8px 12px;background:#1b2833;color:white;border:1px solid #415767;
border-radius:6px;font:inherit;cursor:pointer}button:hover{background:#354958}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,550px),1fr));gap:16px}
figure{margin:0;max-width:640px}img{display:block;width:100%;height:auto;aspect-ratio:16/9}
figcaption{display:flex;justify-content:space-between;margin:4px 0 6px;gap:10px}
strong{color:#57e2bf}small{color:#acbfcd}#info{margin:14px 0;color:#a3bfd1}a{color:#80cfff}
</style>
<h1>Reality View　当前帧几何重建</h1>
<p>640 × 360 原图 · 同一虚拟相机 · 隐去自车 · 仅列自车轮廓遮挡 ≤ 1% 的机位。点击图像查看原文件。</p>
<nav><button id="prev">← 上一张</button><select aria-label="选择视角" id="pick"></select>
<button id="next">下一张 →</button><span id="num"></span></nav>
<div id="info"></div><main></main>
<footer>补全区域图中，绿色为拟合车身，橙色为推断建筑，紫色为路面外推。黑色包含观测、插值、天空和远景。
车辆按汽车和摩托车合计，颜色误差为归一化 RGB 平均绝对误差。图像均来自离线计算。
<a href="metrics.json">逐帧指标</a>　<a href="reference/visibility.json">全部机位审核</a></footer>
<script>
const rows=DATA, pick=document.querySelector('#pick'), main=document.querySelector('main');
for(let r of rows)pick.add(new Option(r.clip+'　f'+Number(r.frame)+'　'+r.yaw+'°'+(r.inside?'　机位在估计建筑内':''),r.path));
const pct=x=>x==null?'—':(x*100).toFixed(1)+'%';
function show(i){
 i=(i+rows.length)%rows.length; pick.selectedIndex=i; const r=rows[i],m=r.metrics.reconstructed;
 location.hash=r.path; document.querySelector('#num').textContent=(i+1)+' / '+rows.length;
 document.querySelector('#info').textContent='车身覆盖率 '+pct(r.metrics.observed.recall)+' → '+pct(m.recall)
 +'　轮廓 IoU '+pct(m.iou)+'　建筑深度命中 '+pct(m.building_depth)+'　自车遮挡 '+pct(r.occluded)
 +(r.inside?'　⚠ 估计镜头在建筑内，无法观测内墙':'');
 main.replaceChildren();
 for(let [id,title] of [['reconstructed','几何与车身补全'],['truth','仿真真值 · 仅评分'],
 ['observed','仅渲染当前可见车身表面'],['baseline','冻结高斯 · step 27187'],
 ['open','关闭建筑补全'],['inferred','补全区域'],['without_depth_prior','关闭预训练深度引导']]){
 let f=document.createElement('figure'), src=id==='truth'?r.reference:'results/'+r.path+'/'+id+'.png';
 let err=r.metrics[id]?'RGB L1　'+r.metrics[id].rgb.toFixed(5):'';
 f.innerHTML='<figcaption><strong>'+title+'</strong><small>'+err+'</small></figcaption><a href="'+src+'"><img width="640" height="360" alt="'+title+'" src="'+src+'"></a>'; main.append(f)}
}
pick.onchange=()=>show(pick.selectedIndex);
document.querySelector('#next').onclick=()=>show(pick.selectedIndex+1);
document.querySelector('#prev').onclick=()=>show(pick.selectedIndex-1);
document.onkeydown=e=>{if(e.target===pick)return;if(e.key==='ArrowLeft')show(pick.selectedIndex-1);
if(e.key==='ArrowRight')show(pick.selectedIndex+1)};
onhashchange=()=>{let i=rows.findIndex(r=>r.path===location.hash.slice(1));if(i>=0&&i!==pick.selectedIndex)show(i)};
show(Math.max(0,rows.findIndex(r=>r.path===(location.hash.slice(1)||'tr-10207-city-f25-yaw-45'))));
</script></html>"""
    (WORK/'index.html').write_text(page.replace('DATA', json.dumps(data)), encoding='utf8')


if __name__ == '__main__':
    main()
