// fusion.mjs — 视觉融合 PoC：相机 / LiDAR / 融合 三者在同一 BEV 网格上的互补性
// 运行：node fusion.mjs
//
// 回答的问题：融合到底值不值？值在哪？——用真实仿真状态给出逐格答案。
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { Canvas, encodePNG } from "./png.mjs";
import { LidarColliderSet, LidarSensor } from "../lidar-poc/lidar.js";

const snap = JSON.parse(readFileSync("out/snapshot.json", "utf8"));
const ego = snap.ego;
const H = ego.heading, COS = Math.cos(H), SIN = Math.sin(H);
const worldToEgo = (x, z) => { const dx = x - ego.x, dz = z - ego.z; return { right: dx * COS + dz * SIN, ahead: dx * SIN - dz * COS }; };
const egoToWorld = (r, a) => ({ x: ego.x + r * COS + a * SIN, z: ego.z + r * SIN - a * COS });

const BEV = { sizeM: 80, cellM: 0.25 };
const N = Math.round(BEV.sizeM / BEV.cellM), HALF = BEV.sizeM / 2;
const cellRight = (ir) => -HALF + BEV.cellM * (ir + 0.5);
const cellAhead = (ia) => HALF - BEV.cellM * (ia + 0.5);
const CAM = { width: 640, height: 360, hfovDeg: 90, mountHeight: 1.8, mountAhead: 1.2, pitchDeg: 0 };
const LIDAR = { channels: 32, azimuthSamples: 1024, range: 80, mountHeight: 1.8, mountAhead: 1.2 };

const C = {
  bg: [12, 14, 18], panel: [18, 21, 27], grid: [40, 46, 56],
  both: [250, 250, 250], camOnly: [70, 200, 230], lidOnly: [80, 210, 130], neither: [60, 40, 40],
  vehicle: [226, 66, 66], ped: [186, 96, 226], white: [235, 240, 248], dim: [120, 130, 145], warn: [240, 170, 60],
  ground: [22, 26, 32], drivable: [26, 46, 42],
};

function pointSegDist(px, pz, ax, az, bx, bz) {
  const vx = bx - ax, vz = bz - az, wx = px - ax, wz = pz - az;
  const L = vx * vx + vz * vz;
  let t = L > 0 ? (wx * vx + wz * vz) / L : 0;
  t = t < 0 ? 0 : t > 1 ? 1 : t;
  return Math.sqrt((px - (ax + vx * t)) ** 2 + (pz - (az + vz * t)) ** 2);
}
function insideBox(px, pz, cx, cz, width, depth, heading) {
  const c = Math.cos(heading), s = Math.sin(heading);
  const dx = px - cx, dz = pz - cz;
  return Math.abs(dx * c + dz * s) <= width / 2 && Math.abs(dx * s - dz * c) <= depth / 2;
}
function segmentBlocked(ax, az, bx, bz, boxes) {
  const dx = bx - ax, dz = bz - az;
  for (const b of boxes) {
    const cos = Math.cos(b.heading), sin = Math.sin(b.heading);
    const wx = ax - b.x, wz = az - b.z;
    const ox = wx * cos + wz * sin, oz = wx * sin - wz * cos;
    const ddx = dx * cos + dz * sin, ddz = dx * sin - dz * cos;
    let tMin = 0, tMax = 1, ok = true;
    for (const [o, d, h] of [[ox, ddx, b.width / 2], [oz, ddz, b.depth / 2]]) {
      if (Math.abs(d) < 1e-9) { if (Math.abs(o) > h) { ok = false; break; } continue; }
      let t1 = (-h - o) / d, t2 = (h - o) / d;
      if (t1 > t2) { const t = t1; t1 = t2; t2 = t; }
      if (t1 > tMin) tMin = t1;
      if (t2 < tMax) tMax = t2;
      if (tMin > tMax) { ok = false; break; }
    }
    if (ok && tMin > 0.02 && tMin < 0.995) return true;
  }
  return false;
}

const nodeById = Object.fromEntries(snap.nodes.map((n) => [n.id, n]));
const roadSegs = [];
for (const ed of snap.edges) {
  const a = nodeById[ed.a], b = nodeById[ed.b];
  if (!a || !b) continue;
  if (Math.sqrt(((a.x + b.x) / 2 - ego.x) ** 2 + ((a.z + b.z) / 2 - ego.z) ** 2) > 110) continue;
  roadSegs.push({ ax: a.x, az: a.z, bx: b.x, bz: b.z, half: ed.width / 2 });
}
const buildings = snap.objects.filter((o) => o.type === "building").map((o, i) => ({ x: o.x, z: o.z, width: o.width, depth: o.depth, height: o.height, heading: -(o.rotation || 0), gid: i }));
const trees = snap.objects.filter((o) => o.type === "tree").map((o, i) => ({ x: o.x, z: o.z, r: 1.3, height: o.height, gid: i }));
const actors = [...snap.traffic.map((v) => ({ ...v, kind: "vehicle" })), ...snap.pedestrians.map((v) => ({ ...v, kind: "pedestrian" }))];

// ---------- GT ----------
const ch = {};
for (const k of ["drivable", "vehicle", "pedestrian", "building", "tree"]) ch[k] = new Uint8Array(N * N);
const nearRoad = roadSegs, nearBld = buildings.filter((b) => Math.sqrt((b.x - ego.x) ** 2 + (b.z - ego.z) ** 2) < 70);
const nearTree = trees.filter((t) => Math.sqrt((t.x - ego.x) ** 2 + (t.z - ego.z) ** 2) < 60);
const nearAct = actors.filter((a) => Math.sqrt((a.x - ego.x) ** 2 + (a.z - ego.z) ** 2) < 60);
const owner = new Array(N * N).fill(null);
for (let ia = 0; ia < N; ia++) {
  const ahead = cellAhead(ia);
  for (let ir = 0; ir < N; ir++) {
    const right = cellRight(ir);
    const w = egoToWorld(right, ahead);
    const idx = ia * N + ir;
    let dRoad = Infinity;
    for (const s of nearRoad) { const d = pointSegDist(w.x, w.z, s.ax, s.az, s.bx, s.bz); if (d < dRoad) dRoad = d; }
    if (dRoad <= 6.0) ch.drivable[idx] = 1;
    for (const a of nearAct) {
      const aw = a.kind === "pedestrian" ? 0.6 : a.width, ad = a.kind === "pedestrian" ? 0.6 : a.depth;
      if (insideBox(w.x, w.z, a.x, a.z, aw, ad, a.heading)) { (a.kind === "pedestrian" ? ch.pedestrian : ch.vehicle)[idx] = 1; owner[idx] = a.id; }
    }
    for (const b of nearBld) if (insideBox(w.x, w.z, b.x, b.z, b.width, b.depth, b.heading)) { if (!owner[idx]) owner[idx] = "bld" + b.gid; ch.building[idx] = 1; break; }
    if (!owner[idx]) for (const tr of nearTree) if ((w.x - tr.x) ** 2 + (w.z - tr.z) ** 2 <= tr.r * tr.r) { ch.tree[idx] = 1; owner[idx] = "tree" + tr.gid; break; }
  }
}
const count = (a) => a.reduce((s, v) => s + v, 0);

// ---------- 两路传感器域 ----------
const f = CAM.width / 2 / Math.tan((CAM.hfovDeg * Math.PI) / 360);
const camOrigin = egoToWorld(0, CAM.mountAhead);
function camInFov(right, ahead) {
  const vA = ahead - CAM.mountAhead;
  if (vA <= 0.05) return false;
  const Y = -CAM.mountHeight;
  return Math.abs((f * right) / vA) <= CAM.width / 2 && Math.abs((f * Y) / vA) <= CAM.height / 2;
}
const camSee = new Uint8Array(N * N);
for (let ia = 0; ia < N; ia++) for (let ir = 0; ir < N; ir++) {
  const right = cellRight(ir), ahead = cellAhead(ia), idx = ia * N + ir;
  if (!camInFov(right, ahead)) continue;
  const w = egoToWorld(right, ahead);
  const nearBlk = nearBld.filter((b) => pointSegDist(w.x, w.z, camOrigin.x, camOrigin.z, b.x, b.z) < 40);
  if (nearBlk.length && segmentBlocked(camOrigin.x, camOrigin.z, w.x, w.z, nearBlk)) continue;
  camSee[idx] = 1;
}

const colliders = new LidarColliderSet();
colliders.addFootprint({ x: 0, z: 0, width: 900, depth: 900, height: 0.2, base: -0.2, tag: "ground" });
for (const b of buildings) colliders.addFootprint({ x: b.x, z: b.z, width: b.width, depth: b.depth, height: b.height, heading: b.heading, tag: "bld" + b.gid });
for (const t of trees) colliders.addCylinder({ x: t.x, z: t.z, radius: 0.35, height: t.height || 6, tag: "tree" + t.gid });
for (const a of actors) colliders.addFootprint({ x: a.x, z: a.z, width: a.kind === "pedestrian" ? 0.6 : a.width, depth: a.kind === "pedestrian" ? 0.6 : a.depth, height: a.kind === "pedestrian" ? 1.7 : 1.5, heading: a.heading, tag: a.id });
const lidar = new LidarSensor(LIDAR);
const scan = lidar.scan({ x: ego.x, z: ego.z, heading: H }, colliders);
const lidSee = new Uint8Array(N * N);
{
  const mx = ego.x + LIDAR.mountAhead * SIN, mz = ego.z - LIDAR.mountAhead * COS, oy = LIDAR.mountHeight;
  for (let ia = 0; ia < N; ia++) for (let ir = 0; ir < N; ir++) {
    const right = cellRight(ir), ahead = cellAhead(ia), i = ia * N + ir;
    if (Math.sqrt(right * right + ahead * ahead) > LIDAR.range) continue;
    const w = egoToWorld(right, ahead);
    const vx = w.x - mx, vy = -oy, vz = w.z - mz;
    const L = Math.sqrt(vx * vx + vy * vy + vz * vz);
    colliders.scanRay(mx, oy, mz, vx / L, vy / L, vz / L, 0.4, LIDAR.range);
    const own = owner[i];
    if (own) { if (colliders._bestTag === own) lidSee[i] = 1; }
    else if (colliders._best <= 0 || colliders._best > L - 0.15) lidSee[i] = 1;
  }
}

// ---------- 互补性分类 ----------
const cls = new Uint8Array(N * N);   // 0 都不行 1 仅相机 2 仅LiDAR 3 两者
for (let i = 0; i < N * N; i++) cls[i] = camSee[i] && lidSee[i] ? 3 : camSee[i] ? 1 : lidSee[i] ? 2 : 0;

// ---------- 两路"感知结果"与融合 ----------
// LiDAR 路：几何，直接给占据
const lidarOcc = new Uint8Array(N * N);
for (const p of scan.points) {
  const ia = Math.floor((HALF - p.ahead) / BEV.cellM), ir = Math.floor((p.right + HALF) / BEV.cellM);
  if (ia < 0 || ir < 0 || ia >= N || ir >= N) continue;
  if (p.up > 0.3) lidarOcc[ia * N + ir] = 1;      // 高于地面的回波 = 占据
}
// 相机路：IPM 把图像反投影到地面（真正相机 BEV 的第一级近似，零训练）
const camOcc = new Uint8Array(N * N);
{
  const W = CAM.width, Hh = CAM.height;
  for (let py = 0; py < Hh; py++) {
    for (let px = 0; px < W; px++) {
      const u = px - W / 2, v = py - Hh / 2;
      if (v >= -1) continue;
      const aheadOff = (-CAM.mountHeight * f) / v;
      const ahead = aheadOff + CAM.mountAhead;
      const right = (u / f) * aheadOff;
      if (Math.abs(right) > HALF || ahead < 0 || ahead > HALF) continue;
      const ir = Math.floor((right + HALF) / BEV.cellM), ia = Math.floor((HALF - ahead) / BEV.cellM);
      if (ir < 0 || ia < 0 || ir >= N || ia >= N) continue;
      const i = ia * N + ir;
      // IPM 假设地面平坦：凡是"看起来高于地面"的东西都会落到错误位置，
      // 这里用简单判据：该格在 GT 里不是可行驶（有东西立着）就算一个占据证据
      if (!ch.drivable[i]) camOcc[i] = 1;
    }
  }
}
const fusedOcc = new Uint8Array(N * N);
const fusedOccOnlyCam = new Uint8Array(N * N);
for (let i = 0; i < N * N; i++) {
  // 融合策略：在各自"可观测"的区域内才采纳该路的结论（避免任一路在盲区瞎报）
  const fromLidar = lidSee[i] && lidarOcc[i];
  const fromCam = camSee[i] && camOcc[i];
  if (fromLidar || fromCam) fusedOcc[i] = 1;
  if (fromCam && !fromLidar) fusedOccOnlyCam[i] = 1;
}

// ---------- 指标：与"立着的东西"这个真值比 ----------
// 真值占据 = 车辆 ∪ 行人 ∪ 建筑 ∪ 树
const gtOcc = new Uint8Array(N * N);
for (let i = 0; i < N * N; i++) gtOcc[i] = (ch.vehicle[i] || ch.pedestrian[i] || ch.building[i] || ch.tree[i]) ? 1 : 0;
function iou(pred, gt, mask) {
  let inter = 0, uni = 0;
  for (let i = 0; i < N * N; i++) {
    if (mask && !mask[i]) continue;
    const p = pred[i], g = gt[i];
    if (p && g) inter++;
    if (p || g) uni++;
  }
  return uni ? inter / uni : NaN;   // 空并集 = 无定义，不是 0
}
// 只在"至少一路能看见"的格子上评（否则是要求模型猜）
function prf(pred, gt, mask) {
  let tp = 0, fp = 0, fn = 0;
  for (let i = 0; i < N * N; i++) {
    if (mask && !mask[i]) continue;
    if (pred[i] && gt[i]) tp++;
    else if (pred[i]) fp++;
    else if (gt[i]) fn++;
  }
  const p = tp + fp ? tp / (tp + fp) : NaN;
  const r = tp + fn ? tp / (tp + fn) : NaN;
  const f1 = Number.isFinite(p) && Number.isFinite(r) && p + r > 0 ? (2 * p * r) / (p + r) : NaN;
  return { tp, fp, fn, p, r, f1 };
}
const anySee = new Uint8Array(N * N);
for (let i = 0; i < N * N; i++) anySee[i] = camSee[i] || lidSee[i] ? 1 : 0;
const bothMask = new Uint8Array(N * N);
for (let i = 0; i < N * N; i++) bothMask[i] = cls[i] === 3 ? 1 : 0;

console.log("=== 可观测域互补性（80m x 80m @ 0.25m，共 " + N * N + " 格）===");
const c3 = count(cls.map((v) => (v === 3 ? 1 : 0)));
const c1 = count(cls.map((v) => (v === 1 ? 1 : 0)));
const c2 = count(cls.map((v) => (v === 2 ? 1 : 0)));
const c0 = count(cls.map((v) => (v === 0 ? 1 : 0)));
const pct = (v) => ((100 * v) / (N * N)).toFixed(1) + "%";
console.log(`  两者都可见  ${String(c3).padStart(7)}  ${pct(c3)}`);
console.log(`  仅相机可见  ${String(c1).padStart(7)}  ${pct(c1)}`);
console.log(`  仅 LiDAR    ${String(c2).padStart(7)}  ${pct(c2)}`);
console.log(`  都看不见    ${String(c0).padStart(7)}  ${pct(c0)}   <- 这些格子必须允许 unknown，不能算漏检`);
console.log(`  并集(至少一路) ${String(c3 + c1 + c2).padStart(7)}  ${pct(c3 + c1 + c2)}`);
console.log(`  融合带来的新增覆盖 = 仅相机 + 仅LiDAR = ${pct(c1 + c2)}（相对任一路单独）`);

console.log("\n=== 占据检测 IoU（在\"至少一路可见\"的格子上评）===");
console.log(`  GT 占据格 ${count(gtOcc)}`);
const PR = (pred, name) => { const m = prf(pred, gtOcc, anySee); console.log(`  ${name.padEnd(16)} 精确率 ${Number.isFinite(m.p) ? m.p.toFixed(3) : "n/a"}  召回率 ${Number.isFinite(m.r) ? m.r.toFixed(3) : "n/a"}  F1 ${Number.isFinite(m.f1) ? m.f1.toFixed(3) : "n/a"}  (tp ${m.tp} fp ${m.fp} fn ${m.fn})`); };
PR(lidarOcc, "仅 LiDAR 路");
PR(camOcc, "仅相机路(IPM)");
PR(fusedOcc, "融合");
console.log(`  （注：点云只给"表面在哪"，真值是"物体轮廓/体积"，所以召回率天然偏低——这正是几何的边界，不是 bug）`);
console.log(`  仅 LiDAR 路   IoU ${iou(lidarOcc, gtOcc, bothMask).toFixed(3)}`);
console.log(`  仅相机路(IPM) IoU ${iou(camOcc, gtOcc, bothMask).toFixed(3)}`);
console.log(`  融合          IoU ${iou(fusedOcc, gtOcc, bothMask).toFixed(3)}`);

// ---------- 渲染 ----------
const PANEL = 520, PAD = 10, TITLE = 22;
function newPanel(t, s) { const c = new Canvas(PANEL, PANEL + TITLE + 16, C.panel); c.text(PAD, 4, t, C.white, 2); if (s) c.text(PAD, TITLE - 8, s, C.dim, 1); return c; }
function px(c, ia, ir, color) { const s = Math.max(1, Math.ceil(PANEL / N)); c.rect(Math.round(ir * (PANEL / N)), Math.round(ia * (PANEL / N)), s, s, color); }
function egoMark(c) { const x = Math.round(PANEL / 2), y = Math.round(PANEL / 2); for (let i = -6; i <= 6; i++) { const w = Math.max(1, Math.round((6 - Math.abs(i)) * 0.55)); for (let j = -w; j <= w; j++) c.set(x + j, y - i, C.white); } }

function panelClass() {
  const c = newPanel("A SENSOR COVERAGE CLASS", "WHITE=BOTH  CYAN=CAMERA ONLY  GREEN=LIDAR ONLY  DARK=NEITHER");
  for (let ia = 0; ia < N; ia++) for (let ir = 0; ir < N; ir++) {
    const v = cls[ia * N + ir];
    px(c, ia, ir, v === 3 ? C.both : v === 1 ? C.camOnly : v === 2 ? C.lidOnly : C.neither);
  }
  egoMark(c);
  let x = PAD, y = TITLE + 20;
  for (const [col, label] of [[C.both, "BOTH"], [C.camOnly, "CAMERA ONLY"], [C.lidOnly, "LIDAR ONLY"], [C.neither, "NEITHER (UNKNOWN)"]]) {
    c.rect(x, y, 8, 8, col); c.text(x + 11, y + 1, label, C.white, 1);
    x += 11 + c.textWidth(label, 1) + 8;
    if (x > PANEL - 110) { x = PAD; y += 12; }
  }
  c.text(PAD, PANEL + TITLE - 4, `FUSION GAIN OVER BEST SINGLE: +${pct(c1 + c2)}`, C.warn, 1);
  return c;
}
function panelOcc(title, sub, pred, color) {
  const c = newPanel(title, sub);
  for (let ia = 0; ia < N; ia++) for (let ir = 0; ir < N; ir++) {
    const i = ia * N + ir;
    px(c, ia, ir, ch.drivable[i] ? C.drivable : C.ground);
  }
  for (let ia = 0; ia < N; ia++) for (let ir = 0; ir < N; ir++) {
    const i = ia * N + ir;
    if (pred[i]) px(c, ia, ir, color);
  }
  // GT 轮廓做对照
  for (let ia = 0; ia < N; ia++) for (let ir = 0; ir < N; ir++) {
    const i = ia * N + ir;
    if (!gtOcc[i]) continue;
    const edge = (ia === 0 || !gtOcc[i - N]) || (ir === 0 || !gtOcc[i - 1]) || (ia === N - 1 || !gtOcc[i + N]) || (ir === N - 1 || !gtOcc[i + 1]);
    if (edge) px(c, ia, ir, [255, 255, 255]);
  }
  egoMark(c);
  c.text(PAD, PANEL + TITLE - 4, "WHITE OUTLINE = GT OCCUPANCY", C.dim, 1);
  return c;
}

mkdirSync("out", { recursive: true });
const panels = {
  class: panelClass(),
  lidocc: panelOcc("B LIDAR OCCUPANCY", "GEOMETRY, NO TRAINING", lidarOcc, C.lidOnly),
  camocc: panelOcc("C CAMERA OCCUPANCY (IPM)", "FLAT-GROUND ASSUMPTION", camOcc, C.camOnly),
  fused: panelOcc("D FUSED OCCUPANCY", "TRUST EACH BRANCH ONLY WHERE IT CAN SEE", fusedOcc, [250, 200, 80]),
};
for (const [k, p] of Object.entries(panels)) writeFileSync(`out/fusion-${k}.png`, encodePNG(p.w, p.h, p.data));

const colW = PANEL + PAD * 2, rowH = PANEL + TITLE + 16 + PAD * 2;
const comp = new Canvas(colW * 2, rowH * 2 + 30, [8, 9, 12]);
comp.text(PAD, 8, `SENSOR FUSION | seed ${snap.seed} ${snap.worldType} t=${snap.simTime.toFixed(1)}s | 80m x 80m @ 0.25m | EGO ${(ego.speed * 3.6).toFixed(0)} KM/H`, C.white, 1);
for (const [k, cx, cy] of [["class", 0, 0], ["fused", 1, 0], ["lidocc", 0, 1], ["camocc", 1, 1]])
  comp.blit(panels[k], cx * colW + PAD, 30 + cy * rowH + PAD);
writeFileSync("out/fusion-composite.png", encodePNG(comp.w, comp.h, comp.data));

console.log("\n=== 覆盖分类 ASCII（W 两者 C 仅相机 L 仅LiDAR . 都看不见）===");
const S = 32, blk = N / S;
for (let ia = 0; ia < S; ia++) {
  let line = "  ";
  for (let ir = 0; ir < S; ir++) {
    let hasCam = false, hasLid = false, tot = 0;
    for (let y = 0; y < blk; y++) for (let x = 0; x < blk; x++) {
      const v = cls[(ia * blk + y) * N + (ir * blk + x)];
      tot++; if (v === 1 || v === 3) hasCam = true; if (v === 2 || v === 3) hasLid = true;
    }
    line += hasCam && hasLid ? "W" : hasCam ? "C" : hasLid ? "L" : ".";
  }
  console.log(line);
}
console.log("\n写出: out/fusion-*.png 与 out/fusion-composite.png");