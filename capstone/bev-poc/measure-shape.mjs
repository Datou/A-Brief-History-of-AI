// measure-shape.mjs — 回答"雷达看到的方块和视觉/GT 对得上吗"，用米和格来量，不靠感觉。
// 做法：把 GT 足迹栅格化成 0.25 m 的 BEV 掩码，再看每个回波点落在掩码的什么位置：
//   inside=回波点在 GT 形状内部（应当 100%）；depth=离 GT 边界的距离（格）。
// 如果是"方块 vs 真车"这种形状差异，回波应当稳稳落在边界上（depth 0~1 格）；
// 如果是"位置/尺寸对不上"（外参偏、朝向符号错、代理体尺寸写错），depth 会出现成片的偏置或 inside 掉下来。
import { Simulation } from "../../_audit/jev/src/simulation.js";
import { heading } from "../../_audit/jev/src/math.js";
import { makeSensors, buildColliders, scanMount, CLASS } from "../../_audit/jev/src/sensors.js";

const G = 0.25, N = 256, HALF = 32;
const col = (r) => Math.floor((r + HALF) / G);
const row = (a) => Math.floor((HALF - a) / G);

function paintMask(sim, cls) {
  const p = sim.player, c = Math.cos(p.heading), s = Math.sin(p.heading);
  const m = new Uint8Array(N * N);
  const ego = (x, z) => { const dx = x - p.x, dz = z - p.z; return [dx * c + dz * s, dx * s - dz * c]; };
  const paint = (r0, a0, w, d, rot) => {
    // 足迹在 ego 帧的 AABB
    const cr = Math.cos(rot), sr = Math.sin(rot);
    let minR = 1e9, maxR = -1e9, minA = 1e9, maxA = -1e9;
    for (const [sx, sz] of [[-1,-1],[1,-1],[1,1],[-1,1]]) {
      const lx = (sx * w) / 2, lz = (sz * d) / 2;
      const wx = r0 + lx * cr - lz * sr, wz = a0 + lx * sr + lz * cr;
      minR = Math.min(minR, wx); maxR = Math.max(maxR, wx); minA = Math.min(minA, wz); maxA = Math.max(maxA, wz);
    }
    for (let R = Math.max(0, col(minR)); R <= Math.min(N-1, col(maxR)); R++)
      for (let A = Math.max(0, row(maxA)); A <= Math.min(N-1, row(minA)); A++) {
        const rr = R * G - HALF + G/2, aa = HALF - A * G - G/2;
        const dx = rr - r0, dz = aa - a0;
        const lx = dx * cr + dz * sr, lz = -dx * sr + dz * cr;
        if (Math.abs(lx) <= w/2 && Math.abs(lz) <= d/2) m[A * N + R] = 1;
      }
  };
  if (cls === CLASS.STRUCTURE) for (const o of sim.world.objects) if (o.type === "building") { const [r0,a0] = ego(o.x,o.z); paint(r0,a0,o.width,o.depth,-(o.rotation||0)); }
  if (cls === CLASS.VEHICLE) for (const v of sim.traffic) { const [r0,a0] = ego(v.x,v.z); paint(r0,a0,v.width,v.depth,v.heading); }
  if (cls === CLASS.PEDESTRIAN) for (const v of sim.pedestrians) { const [r0,a0] = ego(v.x,v.z); paint(r0,a0,0.6,0.6,v.heading||0); }
  if (cls === CLASS.VEGETATION) for (const o of sim.world.objects) if (o.type === "tree") { const [r0,a0] = ego(o.x,o.z);
      for (let R = Math.max(0,col(r0-0.9)); R <= Math.min(N-1,col(r0+0.9)); R++) for (let A = Math.max(0,row(a0+0.9)); A <= Math.min(N-1,row(a0-0.9)); A++) {
        const rr = R*G-HALF+G/2, aa = HALF-A*G-G/2; if ((rr-r0)**2 + (aa-a0)**2 <= 0.81) m[A*N+R] = 1; } }
  return m;
}
// 到非同类格的最近距离（格）：0 = 就在边界上
function depthInside(mask, R, A, max = 6) {
  for (let d = 0; d < max; d++) {
    for (let dx = -d; dx <= d; dx++) for (let dy = -d; dy <= d; dy++) {
      if (Math.max(Math.abs(dx), Math.abs(dy)) !== d) continue;
      const x = R + dx, y = A + dy;
      if (x < 0 || y < 0 || x >= N || y >= N || !mask[y*N+x]) return d;
    }
  }
  return max;
}
const tagClass = (t) => t === "bld" ? CLASS.STRUCTURE : t === "tree" ? CLASS.VEGETATION : t.startsWith("pedestrian") ? CLASS.PEDESTRIAN : t.startsWith("vehicle") ? CLASS.VEHICLE : CLASS.FREE;

const stats = {}; for (const k of ["structure","vehicle","pedestrian","vegetation"]) stats[k] = { n: 0, inside: 0, depth: new Array(7).fill(0), outside: 0 };
let frames = 0;
for (const [seed, type] of [[42,"city"],[7,"city"],[99,"city"],[13,"town"],[31,"town"],[55,"town"],[3,"highway"],[8,"highway"]]) {
  const sim = new Simulation(seed, type);
  const route = sim.world.route.points;
  for (let sTarget = 40; sTarget < route.length - 30; sTarget += 55) {
    const i = route.findIndex((q) => q.s >= sTarget); if (i < 0) continue;
    const a = route[i], b = route[Math.min(route.length-1, i+20)];
    sim.player.x = a.x; sim.player.z = a.z; sim.player.s = a.s; sim.player.heading = heading(a, b);
    for (let k = 0; k < 3; k++) sim.step(0.05);
    const sen = makeSensors(); buildColliders(sim, sen.col);
    const pts = scanMount(sim, sen);
    const masks = { structure: paintMask(sim, CLASS.STRUCTURE), vehicle: paintMask(sim, CLASS.VEHICLE),
                    pedestrian: paintMask(sim, CLASS.PEDESTRIAN), vegetation: paintMask(sim, CLASS.VEGETATION) };
    for (const q of pts) {
      const c = tagClass(q.tag); if (c === CLASS.FREE) continue;
      const name = ["","","vehicle","pedestrian","structure","vegetation"][c];
      const R = col(q.right), A = row(q.ahead);
      if (R < 0 || A < 0 || R >= N || A >= N) continue;
      const st = stats[name]; st.n++;
      if (masks[name][A*N+R]) { st.inside++; st.depth[depthInside(masks[name], R, A)]++; }
      else st.outside++;
    }
    frames++;
  }
}
console.log(`帧数 ${frames}`);
for (const [name, st] of Object.entries(stats)) {
  if (!st.n) continue;
  const pct = (v) => (100*v/st.n).toFixed(2) + "%";
  console.log(`\n${name}: 回波点 ${st.n}`);
  console.log(`  落在 GT 形状内: ${pct(st.inside)}   落在外面: ${pct(st.outside)}`);
  console.log(`  离 GT 边界距离(格, 0=正好在边界上): ${st.depth.map((v,i)=>`${i}:${(100*v/st.n).toFixed(1)}%`).join("  ")}`);
  const mean = st.depth.reduce((s,v,i)=>s+v*i,0)/st.n;
  console.log(`  平均深度 ${mean.toFixed(2)} 格 = ${(mean*G*100).toFixed(1)} cm`);
}