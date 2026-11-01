// smoke.mjs — 冒烟测试：真实 JevPilot 仿真核心能否在 node 里跑
import { Simulation } from "../../_audit/jev/src/simulation.js";
import { signalState } from "../../_audit/jev/src/world.js";

const sim = new Simulation(42, "city");
console.log("世界:", sim.world.type, "seed", sim.world.seed);
console.log("  节点", sim.world.nodes.length, "| 边", sim.world.edges.length, "| 物体", sim.world.objects.length);
console.log("  路线点数", sim.world.route.points.length, "| 长度", sim.world.route.length.toFixed(0), "m");
console.log("  交通车", sim.traffic.length, "| 行人", sim.pedestrians.length);
console.log("  自车起点", sim.player.x.toFixed(1), sim.player.z.toFixed(1), "heading", sim.player.heading.toFixed(2));

// 纯跟踪控制器沿着路线开
function purePursuit(sim, lookahead = 9) {
  const pts = sim.player.route.points;
  let best = 0, bestD = Infinity;
  for (let i = 0; i < pts.length; i++) {
    const d = Math.hypot(pts[i].x - sim.player.x, pts[i].z - sim.player.z);
    if (d < bestD) { bestD = d; best = i; }
  }
  let target = pts[Math.min(pts.length - 1, best + 1)];
  for (let i = best; i < pts.length; i++) {
    const d = Math.hypot(pts[i].x - sim.player.x, pts[i].z - sim.player.z);
    if (d >= lookahead) { target = pts[i]; break; }
  }
  const dx = target.x - sim.player.x, dz = target.z - sim.player.z;
  const cos = Math.cos(sim.player.heading), sin = Math.sin(sim.player.heading);
  const ahead = dx * sin - dz * cos;
  const right = dx * cos + dz * sin;
  const err = Math.atan2(right, Math.max(0.5, ahead));
  sim.steeringInput = Math.max(-1, Math.min(1, -err * 1.6));
  sim.pedals.throttle = 0.55;
  sim.pedals.brake = 0;
}

let steps = 0;
const dt = 1 / 60;
while (sim.time < 14 && !sim.crash && steps < 5000) { purePursuit(sim); sim.step(dt); steps++; }
console.log("\n开 14 秒后:");
console.log("  仿真时间", sim.time.toFixed(2), "s | 步数", steps, "| 崩溃", sim.crash ? sim.crash.type : "无");
console.log("  自车", sim.player.x.toFixed(1), sim.player.z.toFixed(1), "速度", (sim.player.speed * 3.6).toFixed(1), "km/h");
console.log("  行驶距离", sim.distance.toFixed(0), "m | 碰撞", sim.collisions, "| 违规", sim.violations);
console.log("  感知目标数", sim.perception.length, "| 传感器量程", sim.sensorRange);
console.log("  最近 5 个感知:", sim.perception.slice(0, 5).map(o => `${o.type}@${Math.hypot(o.ahead_m, o.right_m).toFixed(1)}m`).join(", "));

// 附近红绿灯
let signals = 0, reds = 0;
for (const n of sim.world.nodes) {
  const d = Math.hypot(n.x - sim.player.x, n.z - sim.player.z);
  if (d < 60) { signals++; const s = signalState(n, sim.time, 0); if (s.color === "red" || s.color === "amber") reds++; }
}
console.log("  60m 内路口", signals, "个（其中红灯/黄灯", reds, "）");
const near = sim.traffic.filter(v => Math.hypot(v.x - sim.player.x, v.z - sim.player.z) < 60);
console.log("  60m 内车辆", near.length, "| 60m 内行人", sim.pedestrians.filter(p => Math.hypot(p.x - sim.player.x, p.z - sim.player.z) < 60).length);