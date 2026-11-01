// check-lane-const.mjs — 把 scene.js 里被替换掉的字面量逐个和 LANE 比，并检查 laneLines() 的几何。
// 为什么不做像素 diff：世界画面每帧都在动，同状态连拍的噪声底就有 65~81 万像素（占 921600 的 70~88%），
// 比任何真实改动都大。这次改动全是"字面量 -> 同名常量"的等值替换，**比数值**才是有效判据。
import { LANE, laneLines } from "file:///D:/brilliant/_audit/jev/src/road-geometry.js";
import { Simulation } from "file:///D:/brilliant/_audit/jev/src/simulation.js";
import { readFileSync } from "node:fs";

const checks = [];
const eq = (name, got, want) => checks.push([name, got === want, `${got} vs ${want}`]);
eq("city.dividerTrim[0] (原 12)", LANE.city.dividerTrim[0], 12);
eq("city.dividerTrim[1] (原 10)", LANE.city.dividerTrim[1], 10);
eq("city.dividerStep (原 8)", LANE.city.dividerStep, 8);
eq("city.dividerLen (原 3.2)", LANE.city.dividerLen, 3.2);
eq("city.edgeTrim*2 (原 18)", LANE.city.edgeTrim * 2, 18);
eq("city.edgeOffset (原 5.5)", LANE.city.edgeOffset, 5.5);
eq("highway.medianHalf*2 (原 2.1)", LANE.highway.medianHalf * 2, 2.1);
eq("highway.edgeOffset (原 11.7)", LANE.highway.edgeOffset, 11.7);
eq("highway.dividerOffset (原 7)", LANE.highway.dividerOffset, 7);
eq("highway.dividerLen (原 3.2)", LANE.highway.dividerLen, 3.2);
eq("highway.connectorInset (原 0.3)", LANE.highway.connectorInset, 0.3);

// scene.js 里那几处不该再有裸字面量
const scene = readFileSync("D:/brilliant/_audit/jev/src/scene.js", "utf8");
checks.push(["scene.js 已改用 LANE.city.dividerTrim", /LANE\.city\.dividerTrim/.test(scene), ""]);
checks.push(["scene.js 已改用 LANE.city.edgeOffset", /LANE\.city\.edgeOffset/.test(scene), ""]);
checks.push(["scene.js 已改用 LANE.highway.edgeOffset", /LANE\.highway\.edgeOffset/.test(scene), ""]);
checks.push(["scene.js 已改用 LANE.highway.dividerOffset", /LANE\.highway\.dividerOffset/.test(scene), ""]);
checks.push(["scene.js 已改用 LANE.highway.medianHalf", /LANE\.highway\.medianHalf/.test(scene), ""]);
checks.push(["scene.js 已改用 LANE.highway.connectorInset", /LANE\.highway\.connectorInset/.test(scene), ""]);
checks.push(["scene.js 不再有 dir * 5.5 这种裸值", !/dir \* 5\.5/.test(scene), ""]);
checks.push(["scene.js 不再有 side * 7 这种裸值", !/side \* 7;/.test(scene), ""]);

// laneLines() 的几何：条数 + 是否落在路面走廊内 + 中心线与道路中心线重合
for (const type of ["city", "highway"]) {
  const sim = new Simulation(42, type);
  const w = sim.world;
  const lines = laneLines(w);
  const nDiv = lines.filter((l) => l.kind === "divider").length;
  const nEdge = lines.filter((l) => l.kind === "edge").length;
  const nMed = lines.filter((l) => l.kind === "median").length;
  console.log(`[${type}] 折线 ${lines.length} 条  divider=${nDiv} edge=${nEdge} median=${nMed}  边数=${w.edges ? w.edges.length : 0} 连接路=${(w.connectorRoads || []).length}`);
  // 每条折线取中点，量它到最近道路中心线的距离，必须 <= 该路半宽
  let maxOff = 0, bad = 0;
  for (const l of lines) {
    const mid = l.pts[Math.floor(l.pts.length / 2)];
    let best = 1e9;
    if (type === "highway") {
      for (const p of w.roadSamples) best = Math.min(best, Math.hypot(p.x - mid.x, p.z - mid.z));
      if (best > 30) bad++;
    } else {
      for (const e of w.edges) {
        const a = w.byId[e.a], b = w.byId[e.b];
        const dx = b.x - a.x, dz = b.z - a.z, L2 = dx * dx + dz * dz || 1;
        let t = ((mid.x - a.x) * dx + (mid.z - a.z) * dz) / L2; t = Math.max(0, Math.min(1, t));
        best = Math.min(best, Math.hypot(mid.x - (a.x + t * dx), mid.z - (a.z + t * dz)));
      }
      maxOff = Math.max(maxOff, best);
      if (best > LANE.city.edgeOffset + 0.5) bad++;
    }
  }
  console.log(`  折线中点到最近道路中心线的最大距离 ${maxOff.toFixed(2)} m（应 <= ${LANE.city.edgeOffset + 0.5}） 超界 ${bad} 条`);
  checks.push([`[${type}] 所有车道线都落在路面走廊内`, bad === 0, `bad=${bad}`]);
  checks.push([`[${type}] divider/edge 两类都存在`, nDiv > 0 && nEdge > 0, ""]);
  checks.push([`[${type}] 折线没有重复缓存问题(两次调用同引用)`, laneLines(w) === lines, ""]);
}

console.log("");
let bad = 0;
for (const [n, ok, extra] of checks) { if (!ok) bad++; console.log((ok ? " OK   " : " FAIL ") + n + (extra ? "   " + extra : "")); }
console.log(bad ? `\n${bad} 项不通过` : "\n全部通过");