// debug2.mjs — 用独立重写的 slab 测试暴力遍历，与 scanRay 的结果对照
import { readFileSync } from "node:fs";
import { LidarColliderSet } from "../lidar-poc/lidar.js";

const snap = JSON.parse(readFileSync("out/snapshot.json", "utf8"));
const ego = snap.ego;
const H = ego.heading, COS = Math.cos(H), SIN = Math.sin(H);
const worldToEgo = (x, z) => { const dx = x - ego.x, dz = z - ego.z; return { right: dx * COS + dz * SIN, ahead: dx * SIN - dz * COS }; };
const egoToWorld = (r, a) => ({ x: ego.x + r * COS + a * SIN, z: ego.z + r * SIN - a * COS });

const buildings = snap.objects.filter((o) => o.type === "building").map((o, i) => ({ x: o.x, z: o.z, width: o.width, depth: o.depth, height: o.height, heading: -(o.rotation || 0), gid: i }));
const actors = [...snap.traffic.map((v) => ({ ...v, kind: "vehicle" })), ...snap.pedestrians.map((v) => ({ ...v, kind: "pedestrian" }))];

const colliders = new LidarColliderSet();
colliders.addFootprint({ x: 0, z: 0, width: 900, depth: 900, height: 0.2, base: -0.2, tag: "ground" });
for (const b of buildings) colliders.addFootprint({ x: b.x, z: b.z, width: b.width, depth: b.depth, height: b.height, heading: b.heading, tag: "bld" + b.gid });
for (const a of actors) colliders.addFootprint({ x: a.x, z: a.z, width: a.kind === "pedestrian" ? 0.6 : a.width, depth: a.kind === "pedestrian" ? 0.6 : a.depth, height: a.kind === "pedestrian" ? 1.7 : 1.5, heading: a.heading, tag: a.id });

// 独立实现：射线 vs 轴对齐盒（先把射线变换到盒子局部坐标，再用最朴素的逐面求交）
function bruteHit(ox, oy, oz, dx, dy, dz, c) {
  const h = c.kind === "box" ? Math.atan2(c.sin, c.cos) : 0;
  const cs = Math.cos(h), sn = Math.sin(h);
  const wx = ox - c.cx, wy = oy - c.cy, wz = oz - c.cz;
  // 转到盒子局部：局部 x = 世界 (cs, sn)；局部 z = 世界 (-sn, cs)
  const lox = wx * cs + wz * sn, loz = -wx * sn + wz * cs, loy = wy;
  const ldx = dx * cs + dz * sn, ldz = -dx * sn + dz * cs, ldy = dy;
  const hx = c.kind === "box" ? c.hx : c.radius, hy = c.kind === "box" ? c.hy : (c.top - c.bottom) / 2, hz = c.kind === "box" ? c.hz : c.radius;
  let tmin = -Infinity, tmax = Infinity;
  const axes = [[lox, ldx, hx], [loy, ldy, hy], [loz, ldz, hz]];
  for (const [o, d, hh] of axes) {
    if (Math.abs(d) < 1e-12) { if (Math.abs(o) > hh) return -1; continue; }
    const t1 = (-hh - o) / d, t2 = (hh - o) / d;
    tmin = Math.max(tmin, Math.min(t1, t2));
    tmax = Math.min(tmax, Math.max(t1, t2));
    if (tmin > tmax) return -1;
  }
  if (tmax < 0) return -1;
  return tmin >= 0 ? tmin : tmax;
}

const mx = ego.x + 1.2 * SIN, mz = ego.z - 1.2 * COS, oy = 1.8;
const a18 = actors.find((a) => a.id === "vehicle-18");
const e18 = worldToEgo(a18.x, a18.z);
const BEV = { cellM: 0.25, sizeM: 80 }, HALF = 40;
const ia = Math.floor((HALF - e18.ahead) / BEV.cellM), ir = Math.floor((e18.right + HALF) / BEV.cellM);
const w = egoToWorld(-HALF + BEV.cellM * (ir + 0.5), HALF - BEV.cellM * (ia + 0.5));
const vx = w.x - mx, vy = -oy, vz = w.z - mz;
const L = Math.sqrt(vx * vx + vy * vy + vz * vz);
const dx = vx / L, dy = vy / L, dz = vz / L;

console.log("射线: 起点 ego帧 right=0 ahead=1.20 y=1.8   目标 ahead=" + ((HALF - BEV.cellM * (ia + 0.5))).toFixed(2));
console.log("\n--- scanRay 的结果 ---");
const tGrid = colliders.scanRay(mx, oy, mz, dx, dy, dz, 0.4, 80);
console.log(`  t=${tGrid.toFixed(3)}  tag=${colliders._bestTag}`);

console.log("\n--- 暴力遍历全部 " + colliders.colliders.length + " 个碰撞体（独立 slab 实现）---");
const hits = [];
for (const c of colliders.colliders) {
  const t = bruteHit(mx, oy, mz, dx, dy, dz, c);
  if (t >= 0.4 && t <= 80) hits.push({ t, tag: c.tag });
}
hits.sort((a, b) => a.t - b.t);
for (const h of hits.slice(0, 6)) console.log(`  t=${h.t.toFixed(3).padStart(8)}  ${h.tag}`);

console.log("\n--- 差异定位 ---");
const bruteFirst = hits[0];
console.log(`  scanRay:  t=${tGrid.toFixed(3)} tag=${colliders._bestTag}`);
console.log(`  暴力首中:  t=${bruteFirst ? bruteFirst.t.toFixed(3) : "-"} tag=${bruteFirst ? bruteFirst.tag : "-"}`);
const gridHit = hits.find((h) => h.tag === colliders._bestTag);
console.log(`  scanRay 报的 tag 在暴力结果里的 t = ${gridHit ? gridHit.t.toFixed(3) : "不存在"}`);
console.log(`  => ${Math.abs((gridHit?.t ?? -1) - tGrid) < 1e-6 ? "几何一致，问题在候选集合/网格" : "几何不一致，问题在 hitBox"}`);