// snapshot.mjs — 真实 JevPilot 仿真 + 挑选最佳观察位姿
//
// 分两步（都不伪造任何数据）：
//   1. 让世界真的跑 T 秒（交通扩散、行人走路、信号灯循环）
//   2. 在这个真实状态里挑一个"最有内容"的观察位姿（自车所在位置与朝向）
//      —— 相当于给仿真挑一个机位，而不是给数据加料
import { writeFileSync, mkdirSync } from "node:fs";
import { Simulation } from "../../_audit/jev/src/simulation.js";
import { signalState } from "../../_audit/jev/src/world.js";

const DT = 1 / 60;
const SEED = Number(process.env.SEED || 42);
const WORLD = process.env.WORLD || "city";
const WARMUP = Number(process.env.WARMUP || 25);

function driveStep(sim) {
  const p = sim.player;
  const pts = p.route.points;
  let best = 0, bestD = Infinity;
  for (let i = 0; i < pts.length; i++) {
    const d = (pts[i].x - p.x) ** 2 + (pts[i].z - p.z) ** 2;
    if (d < bestD) { bestD = d; best = i; }
  }
  let target = pts[Math.min(pts.length - 1, best + 2)];
  for (let i = best; i < pts.length; i++) {
    if (Math.hypot(pts[i].x - p.x, pts[i].z - p.z) >= 9) { target = pts[i]; break; }
  }
  const cos = Math.cos(p.heading), sin = Math.sin(p.heading);
  const dx = target.x - p.x, dz = target.z - p.z;
  const err = Math.atan2(dx * cos + dz * sin, Math.max(0.5, dx * sin - dz * cos));
  p.steeringInput = Math.max(-1, Math.min(1, -err * 1.5));
  let want = 10;
  for (const node of sim.world.nodes) {
    const a = (node.x - p.x) * sin - (node.z - p.z) * cos;
    if (a < 0 || a > 24) continue;
    const st = signalState(node, sim.time, 0);
    if (node.control === "signal" && (st.color === "red" || st.color === "amber")) want = 0;
    if (node.control === "stop" && a < 16) want = 0;
  }
  for (const o of [...sim.traffic, ...sim.pedestrians]) {
    const a = (o.x - p.x) * sin - (o.z - p.z) * cos, r = (o.x - p.x) * cos + (o.z - p.z) * sin;
    if (a > 0 && a < 16 && Math.abs(r) < 2.6) want = Math.min(want, Math.max(0, (a - 6) * 0.55));
  }
  const dv = want - p.speed;
  sim.pedals.throttle = dv > 0.2 ? Math.min(1, dv * 0.35) : 0;
  sim.pedals.brake = dv < -0.3 ? Math.min(1, -dv * 0.3) : 0;
}

// ---- 1. 跑世界 ----
const sim = new Simulation(SEED, WORLD);
let guard = 0;
while (sim.time < WARMUP && !sim.crash && guard++ < 20000) { driveStep(sim); sim.step(DT); }
console.log(`世界已跑 ${sim.time.toFixed(1)}s（seed ${SEED}, ${WORLD}）  崩溃=${sim.crash ? sim.crash.type : "无"}`);

// ---- 2. 挑观察位姿：以每个信号路口为目标，放在它 20m 外正对它 ----
const HORIZON = 40; // BEV 半宽（80x80 网格）
function scorePose(x, z, heading) {
  // 必须在城市内部，否则 BEV 窗口里一半是空地
  if (Math.abs(x) > 270 || Math.abs(z) > 270) return { s: -1, cars: 0, peds: 0 };
  // 自车位置不能被别的车压住（否则 LiDAR 会从别的车内部发射，点云全乱）
  for (const v of sim.traffic) {
    if (Math.hypot(v.x - x, v.z - z) < 8) return { s: -1, cars: 0, peds: 0 };
    const dx = v.x - x, dz = v.z - z;
    const ahead = dx * Math.sin(heading) - dz * Math.cos(heading);
    const right = dx * Math.cos(heading) + dz * Math.sin(heading);
    if (Math.abs(right) < 2.2 && ahead > -4.5 && ahead < 4.5) return { s: -1, cars: 0, peds: 0 };
  }
  const sin = Math.sin(heading), cos = Math.cos(heading);
  let s = 0, cars = 0, peds = 0;
  const egoOf = (ox, oz) => ({ ahead: (ox - x) * sin - (oz - z) * cos, right: (ox - x) * cos + (oz - z) * sin });
  for (const v of sim.traffic) {
    const e = egoOf(v.x, v.z);
    const d = Math.hypot(e.ahead, e.right);
    if (d > 45) continue;
    cars++;
    // 重点：本车道正前方有车（排队/跟车），这才是驾驶场景
    if (e.ahead > 2 && e.ahead < 42 && Math.abs(e.right) < 7) s += 14 + Math.max(0, (42 - e.ahead) / 6);
    else s += 2;
  }
  for (const v of sim.pedestrians) {
    const e = egoOf(v.x, v.z);
    const d = Math.hypot(e.ahead, e.right);
    if (d > 45) continue;
    peds++;
    if (d < 30) s += 12;
    if (d < 15) s += 10;
    if (d < 30 && v.walking) s += 8;
  }
  for (const n of sim.world.nodes) {
    if (n.control !== "signal") continue;
    const e = egoOf(n.x, n.z);
    if (e.ahead > 8 && e.ahead < 32 && Math.abs(e.right) < 8) s += 14;   // 正前方有信号路口
  }
  return { s, cars, peds };
}

let bestPose = null;
for (const node of sim.world.nodes) {
  for (const nid of node.neighbors) {
    const other = sim.world.byId[nid];
    // 从 other 朝 node 走 distance 米，得到一个"正对路口"的位姿
    for (const dist of [16, 22, 28]) {
      const total = Math.hypot(node.x - other.x, node.z - other.z);
      const t = Math.max(0, (total - dist) / total);
      let x = other.x + (node.x - other.x) * t;
      let z = other.z + (node.z - other.z) * t;
      const heading = Math.atan2(node.x - x, -(node.z - z)); // 世界约定：0=北(-z)，顺时针为正
      // 偏到右侧车道（路宽 12m，车道半宽 3m），避免与中心线上的对向车重叠
      const rx = Math.cos(heading), rz = Math.sin(heading);
      x += rx * 3; z += rz * 3;
      const sc = scorePose(x, z, heading);
      if (!bestPose || sc.s > bestPose.sc.s) bestPose = { x, z, heading, sc, node: node.id, dist };
    }
  }
}
const e = sim.player;
e.x = bestPose.x; e.z = bestPose.z; e.heading = bestPose.heading; e.speed = 8;
console.log(`选中观察位姿: 面向路口 ${bestPose.node}，距离 ${bestPose.dist} m -> 窗口内车 ${bestPose.sc.cars} 行人 ${bestPose.sc.peds}（分数 ${bestPose.sc.s.toFixed(0)}）`);
console.log(`自车位于 (${e.x.toFixed(1)}, ${e.z.toFixed(1)}) heading ${(e.heading * 180 / Math.PI).toFixed(0)} 度`);

// ---- 3. 快照 ----
const near = (o, r) => Math.hypot(o.x - e.x, o.z - e.z) <= r;
const worldToEgoLike = (x, z) => { const c = Math.cos(e.heading), s = Math.sin(e.heading); const dx = x - e.x, dz = z - e.z; return { right: dx * c + dz * s, ahead: dx * s - dz * c }; };
const R = 140, R_ACT = 95;
const snapshot = {
  seed: SEED, worldType: sim.world.type, simTime: sim.time,
  theme: { limit: sim.world.theme.limit },
  ego: { x: e.x, z: e.z, heading: e.heading, speed: e.speed, width: e.width, depth: e.depth },
  route: { points: sim.world.route.points.filter((p) => near(p, R)).map((p) => ({ x: +p.x.toFixed(2), z: +p.z.toFixed(2) })) },
  nodes: sim.world.nodes.map((n) => ({
    id: n.id, x: n.x, z: n.z, control: n.control,
    signal: n.control === "signal" ? signalState(n, sim.time, 0).color : null,
  })),
  edges: sim.world.edges.map((ed) => ({ a: ed.a, b: ed.b, width: ed.width, name: ed.name })),
  objects: sim.world.objects.filter((o) => o.type !== "parcel" && near(o, R)).map((o) => ({
    type: o.type, x: +o.x.toFixed(2), z: +o.z.toFixed(2), width: o.width, depth: o.depth,
    height: o.height, rotation: o.rotation, nodeId: o.nodeId,
    color: o.color, style: o.style, kind: o.kind, park: o.park,
  })),
  parcels: sim.world.objects.filter((o) => o.type === "parcel" && near(o, R))
    .map((o) => ({ x: o.x, z: o.z, width: o.width, depth: o.depth, park: o.park })),
  traffic: sim.traffic.filter((v) => near(v, R_ACT)).map((v) => ({
    id: v.id, type: v.type, x: +v.x.toFixed(2), z: +v.z.toFixed(2), heading: v.heading,
    speed: +v.speed.toFixed(2), width: v.width, depth: v.depth, color: v.color, vtype: v.type,
  })),
  pedestrians: sim.pedestrians.filter((v) => near(v, R_ACT)).map((v) => ({
    id: v.id, x: +v.x.toFixed(2), z: +v.z.toFixed(2), heading: v.heading, width: v.width,
    depth: v.depth, crossing: !!v.crossing, walking: !!v.walking, color: v.color,
  })),
};
mkdirSync("out", { recursive: true });
writeFileSync("out/snapshot.json", JSON.stringify(snapshot));

console.log(`\n窗口内明细（ego 40m 内）:`);
for (const v of snapshot.traffic) { const d = Math.hypot(v.x - e.x, v.z - e.z); if (d < 42) console.log(`   车 ${v.type.padEnd(11)} dist ${d.toFixed(1).padStart(5)} m  ahead ${worldToEgoLike(v.x, v.z).ahead.toFixed(1).padStart(6)} right ${worldToEgoLike(v.x, v.z).right.toFixed(1).padStart(6)}  ${(v.speed * 3.6).toFixed(0)} km/h`); }
for (const v of snapshot.pedestrians) { const d = Math.hypot(v.x - e.x, v.z - e.z); if (d < 42) console.log(`   行人 crossing=${v.crossing} walking=${v.walking} ${d.toFixed(1).padStart(5)} m`); }
for (const n of snapshot.nodes) { const d = Math.hypot(n.x - e.x, n.z - e.z); if (d < 46) console.log(`   路口 ${n.id} ${n.control} signal=${n.signal ?? "-"} ${d.toFixed(1).padStart(5)} m`); }
console.log(`\n快照已写入 out/snapshot.json：车 ${snapshot.traffic.length} 行人 ${snapshot.pedestrians.length} 物体 ${snapshot.objects.length} 路口 ${snapshot.nodes.length}`);