// 可行性核对：现有 1132 帧里，信号灯在相机里的**像素尺寸**分布 + 颜色分布。
// 不重新仿真：v4 每帧都记了 ego 位姿与 t，灯是世界里的静态物体，颜色是 signalState(t) 的解析函数。
import { readFileSync, readdirSync } from "node:fs";
import { Simulation } from "../../_audit/jev/src/simulation.js";
import { signalState } from "../../_audit/jev/src/world.js";

const V4 = "data/v4";
const EYE_H = 1.52, EYE_F = 0.40, FOV = 52, W = 512, H = 288;
const fpx = (H / 2) / Math.tan((FOV * Math.PI) / 360);   // 竖直 FOV
const COLORS = ["red", "amber", "green"];
const LAMP_R = 0.17;

let frames = 0, framesWithLight = 0, framesWithUsable = 0;
const byColor = { red: 0, amber: 0, green: 0 };
const sizeHist = { "<2px": 0, "2-3px": 0, "3-4px": 0, "4-6px": 0, "6-10px": 0, ">=10px": 0 };
const distHist = { "0-10m": 0, "10-20m": 0, "20-30m": 0, "30-45m": 0, ">45m": 0 };
let total = 0;
const perShard = [];
for (const shard of readdirSync(V4)) {
  const idx = JSON.parse(readFileSync(`${V4}/${shard}/index.json`, "utf8"));
  const seed = idx.frames[0].seed, type = idx.frames[0].type;
  const sim = new Simulation(seed, type);
  const lights = sim.world.objects.filter((o) => o.type === "traffic_light");
  if (!lights.length) { perShard.push({ shard, lights: 0, inst: 0, usable: 0 }); continue; }
  let inst = 0, usable = 0;
  for (const fr of idx.frames) {
    frames++;
    const [ex, ez, h] = fr.ego, t = fr.t;
    const sn = Math.sin(h), cs = Math.cos(h);
    const eyex = ex + sn * EYE_F, eyez = ez - cs * EYE_F;
    let seen = 0;
    for (const o of lights) {
      const c = signalState(sim.world.byId[o.nodeId], t, o.approach).color;
      const li = COLORS.indexOf(c);
      if (li < 0) continue;                       // walk 相位下没有车灯颜色
      const ly = 4.73 - li * 0.5, lz = 0.22;
      const ca = Math.cos(-o.approach), sa = Math.sin(-o.approach);
      const wx = o.x + lz * sa, wz = o.z + lz * ca;      // local (0, y, 0.22) 经 rotation.y=-approach
      const vx = wx - eyex, vy = ly - EYE_H, vz = wz - eyez;
      const depth = vx * sn + vz * -cs;
      if (depth <= 2) continue;
      const rx = vx * cs + vz * sn;                       // right 分量
      if (Math.abs(rx) > depth * 1.6) continue;           // 水平视野外（84° 半角足够宽）
      const sx = W / 2 + (rx / depth) * fpx, sy = H / 2 - (vy / depth) * fpx;
      if (sx < 0 || sx >= W || sy < 0 || sy >= H) continue;
      const dpx = (2 * LAMP_R / depth) * fpx;
      seen++; inst++; total++;
      byColor[c]++;
      const d = depth;
      if (d < 10) distHist["0-10m"]++; else if (d < 20) distHist["10-20m"]++; else if (d < 30) distHist["20-30m"]++; else if (d < 45) distHist["30-45m"]++; else distHist[">45m"]++;
      if (dpx < 2) sizeHist["<2px"]++; else if (dpx < 3) sizeHist["2-3px"]++; else if (dpx < 4) sizeHist["3-4px"]++;
      else if (dpx < 6) sizeHist["4-6px"]++; else if (dpx < 10) sizeHist["6-10px"]++; else sizeHist[">=10px"]++;
      if (dpx >= 4) usable++;
    }
    if (seen) framesWithLight++;
    if (seen && usable > 0) { /* 该帧至少一盏可用 */ }
  }
  perShard.push({ shard, lights: lights.length, inst, usable });
  if (perShard.length) { /* keep */ }
  // per-frame usable 统计放在下面统一做
  perShard[perShard.length - 1].usable = usable;
}
console.log("总帧数=" + frames + "  含可见信号灯的帧=" + framesWithLight);
console.log("投到画面内的灯实例总数=" + total + "  其中 >=4px 的（可用于训练）=" + Object.entries(sizeHist).filter(([k]) => !["<2px", "2-3px", "3-4px"].includes(k)).reduce((a, [, v]) => a + v, 0));
console.log("像素尺寸分布: " + JSON.stringify(sizeHist));
console.log("距离分布:     " + JSON.stringify(distHist));
console.log("颜色分布:     " + JSON.stringify(byColor));
console.log("每分片（灯物体数 / 实例数）: " + perShard.filter((s) => s.inst).slice(0, 12).map((s) => s.shard + ":" + s.lights + "/" + s.inst).join("  "));