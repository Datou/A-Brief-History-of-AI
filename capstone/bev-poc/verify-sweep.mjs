import { Simulation } from "../../_audit/jev/src/simulation.js";
import { heading } from "../../_audit/jev/src/math.js";
import { makeSensors, buildColliders, scanMount } from "../../_audit/jev/src/sensors.js";
const sim = new Simulation(42, "city");
const r = sim.world.route.points; const i = r.findIndex((q) => q.s >= 120);
sim.player.x = r[i].x; sim.player.z = r[i].z; sim.player.s = r[i].s; sim.player.heading = heading(r[i], r[i + 20]);
for (let k = 0; k < 3; k++) sim.step(0.05);
const S = makeSensors(); buildColliders(sim, S.col);
const still = scanMount(sim, S);
const V = 12, SWEEP = 0.1;
const mov = scanMount(sim, S, null, Math.random, { sweepSec: SWEEP, vAhead: V, vRight: 0 });
console.log(`静止 ${still.length} 点 / 运动中 ${mov.length} 点`);
// 按方位角统计位移（相对扫描中心时刻的特征：az=0 与 az=AZ/2 应分别是 -0.6m 与 0）
const AZ = 1024, byAz = new Map();
for (const q of still) byAz.set(q.sensor + ":" + q.ray, q);
const buckets = new Map();
for (const q of mov) {
  const c = byAz.get(q.sensor + ":" + q.ray); if (!c) continue;
  const az = q.ray % AZ;
  const d = (q.ahead - c.ahead);            // 沿车头方向的位移
  const key = Math.floor(az / 128) * 128;   // 8 个桶
  if (!buckets.has(key)) buckets.set(key, []);
  buckets.get(key).push(d);
}
console.log("方位角    实测沿车头位移(均值)   解析预测");
for (const [k, arr] of [...buckets.entries()].sort((a, b) => a[0] - b[0])) {
  const mean = arr.reduce((x, y) => x + y, 0) / arr.length;
  const pred = V * ((k + 64) / AZ - 0.5) * SWEEP;
  console.log(`  az ${String(k).padStart(4)}-${String(k + 127).padStart(4)}: ${mean.toFixed(4)} m            ${pred.toFixed(4)} m`);
}
const all = [...buckets.values()].flat();
console.log(`全体位移 均值 ${(all.reduce((x,y)=>x+y,0)/all.length).toFixed(4)} m（应≈0，因为扫描中心时刻无偏移）`);