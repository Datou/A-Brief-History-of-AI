// sim-smoke.mjs — 无头仿真冒烟测试：真 Simulation（three-free）在 Node 里跑通，
// 并交叉验证"碰撞代理体"与"GT 分类器"是否描述同一个世界。
import { Simulation } from "../../_audit/jev/src/simulation.js";
import { heading } from "../../_audit/jev/src/math.js";
import { makeSensors, buildColliders, scanMount, classifyPoint, CLASS, CLASS_NAME } from "../../_audit/jev/src/sensors.js";

const t0 = Date.now();
const sim = new Simulation(42, "city");
console.log(`世界生成: ${Date.now() - t0} ms`);
const byType = {};
for (const o of sim.world.objects) byType[o.type] = (byType[o.type] || 0) + 1;
console.log("世界:", sim.world.type, "| 节点", sim.world.nodes.length, "| 物体", JSON.stringify(byType),
  "| 交通", sim.traffic.length, "| 行人", sim.pedestrians.length,
  "| 路线", Math.round(sim.world.route.length), "m");

// 把 ego 放到路线 120 m 处，朝路线方向
const route = sim.world.route.points;
const idx = route.findIndex((p) => p.s >= 120);
const a = route[idx], b = route[Math.min(route.length - 1, idx + 20)];
sim.player.x = a.x; sim.player.z = a.z; sim.player.s = a.s; sim.player.heading = heading(a, b);
console.log(`ego @ s=${a.s.toFixed(0)}m  (${a.x.toFixed(1)}, ${a.z.toFixed(1)})  heading=${sim.player.heading.toFixed(3)}`);

// 让交通动起来（同时确认 step() 在 Node 里正常）
const ts = Date.now();
for (let i = 0; i < 100; i++) sim.step(0.05);
console.log(`100 步 step() = ${Date.now() - ts} ms | sim.time=${sim.time.toFixed(1)} | 移动中的车 ${sim.traffic.filter(v => Math.abs(v.speed) > 0.5).length}/${sim.traffic.length}`);

// 扫描
const s = makeSensors();
buildColliders(sim, s.col);
console.log("代理体:", s.col.colliders.length, "个");
const t1 = Date.now();
const pts = scanMount(sim, s);
const scanMs = Date.now() - t1;
const p = sim.player, cos = Math.cos(p.heading), sin = Math.sin(p.heading);
const world = (q) => ({ x: p.x + q.right * cos + q.ahead * sin, z: p.z + q.right * sin - q.ahead * cos, y: q.up + 1.75 });
console.log(`扫描: ${pts.length} 点 / ${pts.rays} 射线  ${scanMs} ms  (${(pts.length / pts.rays * 100).toFixed(1)}% 命中)`);

// 交叉验证：代理体 tag 推出来的类别  vs  GT 解析式分类
const tagClass = (tag) => tag === "ground" ? CLASS.FREE : tag === "bld" ? CLASS.STRUCTURE : tag === "tree" ? CLASS.VEGETATION
  : tag.startsWith("pedestrian") ? CLASS.PEDESTRIAN : CLASS.VEHICLE;
let agree = 0, disagree = 0; const dis = {};
const hist = {}; const byTag = {};
for (const q of pts) {
  const w = world(q);
  const cTag = tagClass(q.tag), cGt = classifyPoint(sim, w.x, w.z, w.y);
  if (cTag === cGt) agree++;
  else { disagree++; const k = CLASS_NAME[cTag] + "->" + CLASS_NAME[cGt]; dis[k] = (dis[k] || 0) + 1; }
  const hk = q.tag === "ground" ? "ground" : q.tag.startsWith("vehicle") ? "vehicle" : q.tag.startsWith("pedestrian") ? "pedestrian" : q.tag;
  byTag[hk] = (byTag[hk] || 0) + 1;
}
console.log("回波点归属:", JSON.stringify(byTag));
console.log(`tag-vs-GT 分类一致率: ${(100 * agree / pts.length).toFixed(2)}%  (不一致 ${disagree})`);
if (disagree) console.log("  不一致分布:", JSON.stringify(dis));
// 距离分布
const d = pts.map(q => q.distance).sort((x, y) => x - y);
console.log(`距离: min ${d[0].toFixed(2)} p50 ${d[(d.length * 0.5) | 0].toFixed(1)} p90 ${d[(d.length * 0.9) | 0].toFixed(1)} max ${d[d.length - 1].toFixed(1)} m`);