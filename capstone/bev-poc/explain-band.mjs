// 解释"为什么垂直居中那条特别密、连成面"。
// 关键关系：地面点在图像里的行偏移 y = f·h/d（h = 相机离地高，d = 水平距离）。
// d 越大 y 越靠近地平线（y→0，即图像垂直中心），而且是**平方反比式压缩**：
// 相邻俯仰线在地面上的落点间距 d(el) = h_sensor/tan(-el)，投到图像后行距 ~ f·h/d² —— 远处迅速小于 1 像素。
const f = 172;           // 面板 300x168、fov 52°(垂直) 的焦距
const camH = 1.27, sensH = 1.75, RANGE = 60;
const coreCh = 96, coreFov = [-14, 4];
console.log(`面板 f ≈ ${f} px（300x168, fov 52° 垂直）| 相机离地 ${camH} m | 雷达离地 ${sensH} m`);
console.log("\n俯仰角 -> 地面落点距离 -> 图像行偏移（相对中心，向下为正）");
let hits = 0, rows = [];
for (let c = 0; c < coreCh; c++) {
  const el = (coreFov[0] + (coreFov[1] - coreFov[0]) * c / (coreCh - 1)) * Math.PI / 180;
  if (el >= -0.001) continue;
  const d = sensH / Math.tan(-el);
  if (d > RANGE) continue;
  hits++;
  const y = f * camH / d;          // 地面点的图像行偏移
  rows.push({ el: el * 180 / Math.PI, d, y });
}
console.log(`  中心 96 线里有 ${hits} 线的地面落点在 ${RANGE}m 以内（其余打过地平线，无回波）`);
const shown = [0, 1, 5, 10, 20, 40, 60, 80, hits - 1].filter((i) => i < rows.length);
for (const i of shown) { const r = rows[i]; console.log(`  el ${r.el.toFixed(2).padStart(6)}°  d ${r.d.toFixed(1).padStart(5)} m  y ${r.y.toFixed(1).padStart(5)} px`); }
const yNear = rows[0].y, yFar = rows[rows.length - 1].y;
console.log(`\n  这 ${hits} 条线在图像上只占 ${(yNear - yFar).toFixed(1)} px 的高度（${yFar.toFixed(1)} ~ ${yNear.toFixed(1)} px）`);
console.log(`  -> 平均 ${((yNear - yFar) / hits).toFixed(2)} px/线：**远小于像素网格**，必然并成一条实心带`);
console.log("\n  分段看每像素能挤几条线：");
for (const [d0, d1] of [[3, 7], [7, 10], [10, 20], [20, 30], [30, 60]]) {
  const seg = rows.filter((r) => r.d >= d0 && r.d < d1);
  if (seg.length < 2) continue;
  const span = Math.abs(seg[0].y - seg[seg.length - 1].y);
  console.log(`    ${String(d0).padStart(2)}-${String(d1).padStart(2)} m: ${String(seg.length).padStart(2)} 条线 -> ${span.toFixed(1).padStart(5)} px  => ${(seg.length / Math.max(0.5, span)).toFixed(1)} 条/px`);
}