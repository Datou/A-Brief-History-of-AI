// debug-visibility.mjs — 诊断 LiDAR 可见性判据为什么把正前方的车判成 occluded
import { readFileSync } from "node:fs";
import { LidarColliderSet, LidarSensor } from "../lidar-poc/lidar.js";

const snap = JSON.parse(readFileSync("out/snapshot.json", "utf8"));
const ego = snap.ego;
const H = ego.heading, COS = Math.cos(H), SIN = Math.sin(H);
const worldToEgo = (x, z) => { const dx = x - ego.x, dz = z - ego.z; return { right: dx * COS + dz * SIN, ahead: dx * SIN - dz * COS }; };
const egoToWorld = (r, a) => ({ x: ego.x + r * COS + a * SIN, z: ego.z + r * SIN - a * COS });
const BEV = { sizeM: 80, cellM: 0.25 };
const N = BEV.sizeM / BEV.cellM, HALF = BEV.sizeM / 2;
const cellRight = (ir) => -HALF + BEV.cellM * (ir + 0.5);
const cellAhead = (ia) => HALF - BEV.cellM * (ia + 0.5);

const nodeById = Object.fromEntries(snap.nodes.map((n) => [n.id, n]));
const buildings = snap.objects.filter((o) => o.type === "building").map((o, i) => ({ x: o.x, z: o.z, width: o.width, depth: o.depth, height: o.height, heading: -(o.rotation || 0), gid: i }));
const trees = snap.objects.filter((o) => o.type === "tree").map((o, i) => ({ x: o.x, z: o.z, height: o.height, gid: i }));
const actors = [...snap.traffic.map((v) => ({ ...v, kind: "vehicle" })), ...snap.pedestrians.map((v) => ({ ...v, kind: "pedestrian" })), { id: "ego", kind: "vehicle", x: ego.x, z: ego.z, heading: ego.heading, width: ego.width, depth: ego.depth }];

const colliders = new LidarColliderSet();
colliders.addFootprint({ x: 0, z: 0, width: 900, depth: 900, height: 0.2, base: -0.2, tag: "ground" });
for (const b of buildings) colliders.addFootprint({ x: b.x, z: b.z, width: b.width, depth: b.depth, height: b.height, heading: b.heading, tag: "bld" + b.gid });
for (const t of trees) colliders.addCylinder({ x: t.x, z: t.z, radius: 0.35, height: t.height || 6, tag: "tree" + t.gid });
for (const a of actors) {
  if (a.id === "ego") continue;
  colliders.addFootprint({ x: a.x, z: a.z, width: a.kind === "pedestrian" ? 0.6 : a.width, depth: a.kind === "pedestrian" ? 0.6 : a.depth, height: a.kind === "pedestrian" ? 1.7 : 1.5, heading: a.heading, tag: a.id });
}
console.log("碰撞体数量:", colliders.colliders.length);
console.log("车辆碰撞体 tag:", colliders.colliders.filter(c => c.tag.startsWith("vehicle")).map(c => c.tag).join(", "));

// 逐格归属（复刻 render.mjs 的逻辑）
const owner = new Array(N * N).fill(null);
const nearAct = actors.filter((a) => Math.hypot(a.x - ego.x, a.z - ego.z) < 60);
const nearBld = buildings.filter((b) => Math.hypot(b.x - ego.x, b.z - ego.z) < 70);
const nearTree = trees.filter((t) => Math.hypot(t.x - ego.x, t.z - ego.z) < 60);
function insideBox(px, pz, cx, cz, width, depth, heading) {
  const c = Math.cos(heading), s = Math.sin(heading);
  const dx = px - cx, dz = pz - cz;
  return Math.abs(dx * c + dz * s) <= width / 2 && Math.abs(dx * s - dz * c) <= depth / 2;
}
for (let ia = 0; ia < N; ia++) for (let ir = 0; ir < N; ir++) {
  const w = egoToWorld(cellRight(ir), cellAhead(ia));
  const idx = ia * N + ir;
  for (const a of nearAct) if (insideBox(w.x, w.z, a.x, a.z, a.kind === "pedestrian" ? 0.6 : a.width, a.kind === "pedestrian" ? 0.6 : a.depth, a.heading)) { owner[idx] = a.id; }
  for (const b of nearBld) if (insideBox(w.x, w.z, b.x, b.z, b.width, b.depth, b.heading)) { if (!owner[idx]) owner[idx] = "bld" + b.gid; break; }
}

const mx = ego.x + 1.2 * SIN, mz = ego.z - 1.2 * COS, oy = 1.8;
console.log("\n=== 逐个动态物体的格心诊断 ===");
for (const a of actors) {
  if (a.id === "ego") continue;
  const e = worldToEgo(a.x, a.z);
  const d = Math.hypot(e.right, e.ahead);
  if (d > 45) continue;
  const ia = Math.floor((HALF - e.ahead) / BEV.cellM), ir = Math.floor((e.right + HALF) / BEV.cellM);
  const idx = ia * N + ir;
  const w = egoToWorld(cellRight(ir), cellAhead(ia));
  const vx = w.x - mx, vy = -oy, vz = w.z - mz;
  const L = Math.sqrt(vx * vx + vy * vy + vz * vz);
  const t = colliders.scanRay(mx, oy, mz, vx / L, vy / L, vz / L, 0.4, 80);
  console.log(`  ${a.id.padEnd(12)} ahead=${e.ahead.toFixed(1).padStart(6)} right=${e.right.toFixed(1).padStart(6)} | owner=${String(owner[idx]).padEnd(12)} 命中tag=${String(colliders._bestTag).padEnd(12)} t=${t.toFixed(2).padStart(6)} L=${L.toFixed(2).padStart(6)} 判定=${colliders._bestTag === owner[idx] ? "可见" : "遮挡"}`);
}

// 找一个空的可行驶格做对照
console.log("\n=== 对照：正前方 8m 的空路格 ===");
{
  const ia = Math.floor((HALF - 8) / BEV.cellM), ir = Math.floor((0 + HALF) / BEV.cellM);
  const idx = ia * N + ir;
  const w = egoToWorld(cellRight(ir), cellAhead(ia));
  const vx = w.x - mx, vy = -oy, vz = w.z - mz;
  const L = Math.sqrt(vx * vx + vy * vy + vz * vz);
  const t = colliders.scanRay(mx, oy, mz, vx / L, vy / L, vz / L, 0.4, 80);
  console.log(`  owner=${owner[idx]} 命中tag=${colliders._bestTag} t=${t.toFixed(2)} L=${L.toFixed(2)}`);
}
// ---------- 追加：命中点定位 ----------
console.log("\n=== 命中点定位（射线指向 vehicle-18 的格心）===");
const a18 = actors.find((a) => a.id === "vehicle-18");
const e18 = worldToEgo(a18.x, a18.z);
{
  const ia = Math.floor((HALF - e18.ahead) / BEV.cellM), ir = Math.floor((e18.right + HALF) / BEV.cellM);
  const w = egoToWorld(cellRight(ir), cellAhead(ia));
  const vx = w.x - mx, vy = -oy, vz = w.z - mz;
  const L = Math.sqrt(vx * vx + vy * vy + vz * vz);
  const t = colliders.scanRay(mx, oy, mz, vx / L, vy / L, vz / L, 0.4, 80);
  const hx = mx + t * (vx / L), hy = oy + t * (vy / L), hz = mz + t * (vz / L);
  const he = worldToEgo(hx, hz);
  console.log(`  射线起点(ego帧): right=${worldToEgo(mx, mz).right.toFixed(2)} ahead=${worldToEgo(mx, mz).ahead.toFixed(2)} y=${oy}`);
  console.log(`  目标格心(ego帧): right=${e18.right.toFixed(2)} ahead=${e18.ahead.toFixed(2)}   命中 t=${t.toFixed(2)} / L=${L.toFixed(2)}`);
  console.log(`  命中点(ego帧):   right=${he.right.toFixed(2)} ahead=${he.ahead.toFixed(2)} y=${hy.toFixed(2)}   命中 tag=${colliders._bestTag}`);
  console.log("  命中点 3m 内的碰撞体:");
  for (const c of colliders.colliders) {
    const ce = worldToEgo(c.cx, c.cz);
    const d = Math.hypot(c.cx - hx, c.cz - hz);
    if (d < 3) console.log(`    ${String(c.tag).padEnd(12)} kind=${c.kind} center(ego)=(${ce.right.toFixed(2)}, ${ce.ahead.toFixed(2)}) y=[${(c.cy - (c.hy || 0)).toFixed(2)},${(c.cy + (c.hy || 0)).toFixed(2)}] d=${d.toFixed(2)}`);
  }
}