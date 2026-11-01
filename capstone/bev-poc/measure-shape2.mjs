// measure-shape2.mjs — 用解析有符号距离回答"雷达的方块 vs 视觉的形状差多少"。
// 对每个回波点找到它命中的那个物体，在物体自身坐标系里算到矩形边界的距离：
//   sd = max(|lx|-w/2, |lz|-d/2)，sd≈0 = 回波正好落在 GT/视觉 的表面上。
// 判据：|sd| <= 0.125 m 就是"子格"（0.25 m 栅格的一半），比这更小就无法在 BEV 上区分。
import { Simulation } from "../../_audit/jev/src/simulation.js";
import { heading } from "../../_audit/jev/src/math.js";
import { makeSensors, buildColliders, scanMount } from "../../_audit/jev/src/sensors.js";

function local(dx, dz, h) { const c = Math.cos(h), s = Math.sin(h); return [dx * c + dz * s, dx * s - dz * c]; }

const rows = { structure: [], vehicle: [], pedestrian: [], vegetation: [], unmatched: [] };
const vehTop = [];   // 车辆回波的高度分布（厘米）——这里才是"方块 vs 车"真正差的地方
for (const [seed, type] of [[42,"city"],[7,"city"],[99,"city"],[13,"town"],[31,"town"],[55,"town"],[3,"highway"],[8,"highway"]]) {
  const sim = new Simulation(seed, type);
  const route = sim.world.route.points;
  for (let sT = 40; sT < route.length - 30; sT += 70) {
    const i = route.findIndex((q) => q.s >= sT); if (i < 0) continue;
    const a = route[i], b = route[Math.min(route.length-1, i+20)];
    sim.player.x = a.x; sim.player.z = a.z; sim.player.s = a.s; sim.player.heading = heading(a, b);
    for (let k = 0; k < 3; k++) sim.step(0.05);
    const sen = makeSensors(); buildColliders(sim, sen.col);
    const p = sim.player, cos = Math.cos(p.heading), sin = Math.sin(p.heading);
    for (const q of scanMount(sim, sen)) {
      if (q.tag === "ground" || q.tag === "tree" && false) continue;
      const wx = p.x + q.right * cos + q.ahead * sin, wz = p.z + q.right * sin - q.ahead * cos, wy = q.up + 1.75;
      // 找命中的那个物体：类别由 tag 给出，再在同类里找 |sd| 最小的
      let best = null, bestAbs = 1e9;
      const consider = (kind, cx, cz, w, d, h, obj) => {
        const [lx, lz] = local(wx - cx, wz - cz, h);
        const sd = Math.max(Math.abs(lx) - w / 2, Math.abs(lz) - d / 2);
        if (Math.abs(sd) < bestAbs) { bestAbs = Math.abs(sd); best = { kind, sd, top: obj }; }
      };
      if (q.tag === "bld") { for (const o of sim.world.objects) if (o.type === "building") consider("structure", o.x, o.z, o.width, o.depth, -(o.rotation||0), o.height); }
      else if (q.tag === "tree") { for (const o of sim.world.objects) if (o.type === "tree") { const dx = wx-o.x, dz = wz-o.z; consider("vegetation", o.x, o.z, 1.8, 1.8, 0, o.height); } }
      else if (q.tag.startsWith("pedestrian")) { for (const v of sim.pedestrians) consider("pedestrian", v.x, v.z, 0.6, 0.6, v.heading||0, 1.7); }
      else if (q.tag.startsWith("vehicle")) { for (const v of sim.traffic) consider("vehicle", v.x, v.z, v.width, v.depth, v.heading, 1.5); }
      if (best && bestAbs <= 0.5) { rows[best.kind].push(best.sd); if (best.kind === "vehicle") vehTop.push(wy); }
      else rows.unmatched.push(bestAbs);
    }
  }
}
const P = (a, f) => { const s = [...a].sort((x, y) => x - y); return s.length ? s[Math.floor(f * (s.length - 1))] : NaN; };
console.log("相对 GT 表面的有符号距离（米；正=在物体外，负=在物体内）");
for (const [k, v] of Object.entries(rows)) {
  if (!v.length) continue;
  const sub = v.filter((x) => Math.abs(x) <= 0.125).length;
  console.log(`  ${k.padEnd(12)} n=${String(v.length).padStart(8)}  p05 ${P(v,0.05).toFixed(3)}  p50 ${P(v,0.5).toFixed(3)}  p95 ${P(v,0.95).toFixed(3)}   子格(|sd|<=12.5cm)占比 ${(100*sub/v.length).toFixed(2)}%`);
}
console.log(`\n车辆回波高度分布（米，绝对值）：p05 ${P(vehTop,0.05).toFixed(2)}  p50 ${P(vehTop,0.5).toFixed(2)}  p95 ${P(vehTop,0.95).toFixed(2)}  max ${Math.max(...vehTop).toFixed(2)}`);
console.log("  参照：我的碰撞盒车高 1.50 m；视觉车体 0.73±0.32（引擎盖顶 1.05）+ 车顶 1.696+0.02 ≈ 1.72 m");