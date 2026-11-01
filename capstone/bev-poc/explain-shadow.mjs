// 证明"车后确实有遮挡阴影"，并算清它为什么在 driver 视角图里看不见。
import { Simulation } from "../../_audit/jev/src/simulation.js";
import { heading } from "../../_audit/jev/src/math.js";
import { makeSensors, buildColliders, scanMount } from "../../_audit/jev/src/sensors.js";

const sim = new Simulation(42, "city");
const route = sim.world.route.points;
// 找一台车，把 ego 放到它正后方 12 m（保证前方有车）
const rnd = (s) => { let x = s; return () => (x = (x * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff; };
let placed = null;
for (const sT of [60, 120, 180, 240, 300, 360]) {
  const i = route.findIndex((q) => q.s >= sT); if (i < 0) continue;
  const a = route[i], b = route[Math.min(route.length - 1, i + 20)];
  sim.player.x = a.x; sim.player.z = a.z; sim.player.s = a.s; sim.player.heading = heading(a, b);
  for (let k = 0; k < 3; k++) sim.step(0.05);
  const p = sim.player, cs = Math.cos(p.heading), sn = Math.sin(p.heading);
  const lead = sim.traffic.filter((v) => {
    const dx = v.x - p.x, dz = v.z - p.z;
    const ahead = dx * sn - dz * cs;
    return ahead > 6 && ahead < 20;
  });
  if (lead.length) { placed = { a, lead: lead[0] }; break; }
}
if (!placed) { console.log("这批 seed 没找到合适的前车，换个 seed 也可以"); process.exit(0); }
const S = makeSensors(); buildColliders(sim, S.col);
const p = sim.player, cs = Math.cos(p.heading), sn = Math.sin(p.heading);
const v = placed.lead;
const vAhead = (v.x - p.x) * sn - (v.z - p.z) * cs;
console.log(`前车 ${v.id} (${v.type}) 在正前方 ${vAhead.toFixed(1)} m，尺寸 ${v.width}x${v.depth}，高 1.5 m`);
// 车在传感器坐标系里张开的方位角窗口
const halfW = v.width / 2 + 0.15, d0 = vAhead - v.depth / 2, d1 = vAhead + v.depth / 2;
const az0 = Math.atan2(-halfW, d0) * 180 / Math.PI, az1 = Math.atan2(halfW, d0) * 180 / Math.PI;
console.log(`它在传感器处张开的角度: ${az0.toFixed(1)}° ~ ${az1.toFixed(1)}°（车身近端 ${d0.toFixed(1)} m, 远端 ${d1.toFixed(1)} m）`);
const pts = scanMount(sim, S);
// 把点按方位分到 1° 桶，记录"被车身窗口覆盖的方位"与"窗口外 3° 的对照方位"的距离分布
const AZ = 1024;
const inWin = [], outWin = [];
for (const q of pts) {
  const az = (2 * Math.PI * (q.ray % AZ)) / AZ - Math.PI;        // -180..180, 0=正前
  const azDeg = az * 180 / Math.PI;
  const inW = azDeg > az0 + 1 && azDeg < az1 - 1;                // 车身正后方（留 1° 余量避开边缘）
  const outW = azDeg > az1 + 3 && azDeg < az1 + 12;              // 旁边（对照）
  if (inW) inWin.push(q.distance);
  if (outW) outWin.push(q.distance);
}
const stat = (a, name) => {
  if (!a.length) { console.log(`  ${name}: 无回波`); return; }
  a.sort((x, y) => x - y);
  const q = (f) => a[Math.floor(f * (a.length - 1))];
  console.log(`  ${name}: ${a.length} 个回波, 距离 min ${a[0].toFixed(1)} / p25 ${q(0.25).toFixed(1)} / 中位 ${q(0.5).toFixed(1)} / p75 ${q(0.75).toFixed(1)} / max ${a[a.length-1].toFixed(1)} m`);
  // 按距离分段计数，看有没有"空档"
  const bins = new Array(12).fill(0);
  for (const d of a) bins[Math.min(11, Math.floor(d / 5))]++;
  console.log(`    5m 分段计数: ${bins.map((n, i) => `${i*5}-${i*5+5}:${n}`).join(" ")}`);
};
console.log("\n=== 车身正后方的方位窗口内 ===");
stat(inWin, "窗口内");
console.log("=== 旁边 3~12° 的对照方位 ===");
stat(outWin, "对照");
// 车身轮廓在图像里的行范围 vs 阴影地面的行范围（f=172, 相机高 1.27, 雷达高 1.75）
const f = 172, camH = 1.27, H = 168, cy = H / 2;
const yOf = (dist, height) => cy - f * (height - camH) / dist;    // height = 世界高度
const carTop = yOf(d0, 1.5), carBottom = yOf(d0, 0);
const shadowNear = yOf(d1, 0), shadowFar = yOf(60, 0);
console.log(`\n=== 图像平面（f=${f}px, 面板高 ${H}）===`);
console.log(`  车身自身轮廓: 行 ${carTop.toFixed(1)} ~ ${carBottom.toFixed(1)}  (高 ${(carBottom-carTop).toFixed(1)} px)`);
console.log(`  车后阴影地面(${d1.toFixed(1)}~60m): 行 ${shadowFar.toFixed(1)} ~ ${shadowNear.toFixed(1)}  (高 ${(shadowNear-shadowFar).toFixed(1)} px)`);
const contained = shadowNear <= carBottom && shadowFar >= carTop;
console.log(`  阴影行范围是否被车身轮廓完全含住: ${contained ? "是 ✓ -> driver 视角里看不见（被车自己挡住）" : "否 -> 应当可见"}`);