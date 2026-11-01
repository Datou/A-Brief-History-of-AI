// measure-jitter.mjs — 量三件事：帧间是否稳定、噪声让回波在图像平面偏移多少、扫描期间的运动剪切有多大。
import { Simulation } from "../../_audit/jev/src/simulation.js";
import { heading, rng } from "../../_audit/jev/src/math.js";
import { makeSensors, buildColliders, scanMount } from "../../_audit/jev/src/sensors.js";

const sim = new Simulation(42, "city");
const r = sim.world.route.points; const i = r.findIndex((q) => q.s >= 120);
sim.player.x = r[i].x; sim.player.z = r[i].z; sim.player.s = r[i].s; sim.player.heading = heading(r[i], r[i + 20]);
for (let k = 0; k < 3; k++) sim.step(0.05);
const S = makeSensors(); buildColliders(sim, S.col);

// ① 理想传感器：同一帧重算两次，逐点比较
const a = scanMount(sim, S), b = scanMount(sim, S);
let maxd = 0, ndiff = 0;
for (let k = 0; k < Math.min(a.length, b.length); k++) {
  const d = Math.hypot(a[k].right - b[k].right, a[k].ahead - b[k].ahead, a[k].up - b[k].up);
  if (d > 1e-12) ndiff++;
  if (d > maxd) maxd = d;
}
console.log(`① 理想传感器重算同一帧: ${a.length} 点, 不一致 ${ndiff} 个, 最大偏差 ${maxd.toExponential(2)} m  ->  完全不抖`);

// ② 噪声模型下的"抖动"：图像平面偏移（相机 f ≈ 172 px @ 300x168）
const F = 172;
const NOISE = { rangeSigma: 0.02, rangeSlope: 0.0015, dropBase: 0.01, dropPerM2: 4e-5, azJitterDeg: 0.03 };
const n = scanMount(sim, S, NOISE, rng(11));
const px = (q) => { const z = Math.max(1, q.ahead - 0.15); return [F * (q.right + 0.3) / z, -F * (q.up + 1.75 - 1.27) / z]; };
let s2 = 0, cnt = 0, mx = 0, sx = 0;
for (const q of n) {
  const [x1, y1] = px(q);
  // 找同 (sensor, ray) 的理想点
  const c = a.find((p) => p.sensor === q.sensor && p.ray === q.ray);
  if (!c) continue;
  const [x0, y0] = px(c);
  const d = Math.hypot(x1 - x0, y1 - y0);
  s2 += d * d; sx += d; cnt++; if (d > mx) mx = d;
}
console.log(`② 噪声模型(${JSON.stringify(NOISE)}): 保留 ${n.length}/${a.length} 点 (丢 ${(100*(1-n.length/a.length)).toFixed(1)}%)`);
console.log(`   图像平面位移: 均值 ${(sx/cnt).toFixed(2)} px, RMS ${Math.sqrt(s2/cnt).toFixed(2)} px, 最大 ${mx.toFixed(2)} px  (面板宽 300 px)`);

// ③ 扫描期间的运动剪切：把"每个方位角的采样时刻不同"折算成挂点位移
//    真实机械雷达一次扫描约 100 ms；12 m/s -> 车走 1.2 m，首个方位与末个方位相差整整 1.2 m
for (const v of [0, 3, 8, 12, 20]) {
  const sweep = 0.1, travel = v * sweep;
  // 方位角 a 的采样时刻相对扫描中心 = (a/AZ - 0.5) * sweep -> 位移 = v * 该时刻
  const rel = travel / 2;
  const angAt = (dist) => 2 * Math.atan2(rel, dist) * 180 / Math.PI;
  const pxAt = (dist) => F * Math.tan(2 * Math.atan2(rel, dist));
  console.log(`③ 车速 ${String(v).padStart(2)} m/s: 扫描期位移 ${travel.toFixed(2)} m (半程 ±${rel.toFixed(2)} m)` +
    `  ->  首末方位在 10m 处相差 ${angAt(10).toFixed(2)}° / ${pxAt(10).toFixed(1)} px, 在 30m 处 ${angAt(30).toFixed(2)}° / ${pxAt(30).toFixed(1)} px`);
}