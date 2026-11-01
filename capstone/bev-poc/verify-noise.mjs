import { Simulation } from "../../_audit/jev/src/simulation.js";
import { heading } from "../../_audit/jev/src/math.js";
import { makeSensors, buildColliders, scanMount } from "../../_audit/jev/src/sensors.js";
import { rng } from "../../_audit/jev/src/math.js";
const sim = new Simulation(42, "city");
const r = sim.world.route.points; const i = r.findIndex(q => q.s >= 120);
sim.player.x = r[i].x; sim.player.z = r[i].z; sim.player.s = r[i].s; sim.player.heading = heading(r[i], r[i+20]);
for (let k = 0; k < 3; k++) sim.step(0.05);
const S = makeSensors(); buildColliders(sim, S.col);
const clean = scanMount(sim, S);
console.log(`理想传感器: ${clean.length} 点`);
// 同一帧再扫一次（无噪声）应完全一致
const clean2 = scanMount(sim, S);
let same = clean.length === clean2.length && clean.every((q, k) => q.right === clean2[k].right && q.ahead === clean2[k].ahead);
console.log(`无噪声可复现: ${same ? "是" : "否"}`);
const NOISE = { rangeSigma: 0.02, rangeSlope: 0.0015, dropBase: 0.01, dropPerM2: 4e-5, azJitterDeg: 0.03 };
const rnd = rng(7);
const noisy = scanMount(sim, S, NOISE, rnd);
console.log(`加噪后: ${noisy.length} 点 (丢点 ${(100*(1-noisy.length/clean.length)).toFixed(1)}%)`);
// 逐点配对的误差（同一方向上的点顺序不变，除了被丢掉的）
let errs = [], dropsFar = 0, dropsNear = 0;
let j = 0;
for (const c of clean) {
  while (j < noisy.length && (noisy[j].sensor < c.sensor || (noisy[j].sensor === c.sensor && noisy[j].ray < c.ray))) j++;
  const n = noisy[j];
  if (!n || n.sensor !== c.sensor || n.ray !== c.ray) { if (c.distance > 25) dropsFar++; else dropsNear++; continue; }
  errs.push(n.distance - c.distance);
}
const mean = errs.reduce((a,b)=>a+b,0)/errs.length;
const sd = Math.sqrt(errs.reduce((a,b)=>a+(b-mean)**2,0)/errs.length);
console.log(`配对 ${errs.length} 点: 距离误差 均值 ${(100*mean).toFixed(2)} cm, 标准差 ${(100*sd).toFixed(2)} cm (设定 sigma 2cm + 0.15%/m)`);
console.log(`被丢的点: 近处(<25m) ${dropsNear}, 远处 ${dropsFar}`);
// 外参误差注入自检
const EXT = { rangeSigma: 0, dropBase: 0, dropPerM2: 0, extrinsic: { dr: 0.5, da: 0.3, dyaw: 0.05 } };
const ext = scanMount(sim, S, EXT, rng(1));
let de = [];
for (let k = 0; k < Math.min(clean.length, ext.length); k++) de.push(Math.hypot(ext[k].right-clean[k].right, ext[k].ahead-clean[k].ahead));
console.log(`外参注入 dr=0.5 da=0.3 dyaw=0.05: 点位平移 中位数 ${(de.sort((a,b)=>a-b)[de.length>>1]*100).toFixed(1)} cm`);