// fusion-camera.mjs — 诚实的融合链路：几何光线投射出相机图 -> IPM 只读图像 -> 与 LiDAR 融合
// 关键：相机的 BEV 完全从"图像像素"推出来，不读真值（上一版的相机分支读了 GT，不算感知）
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
const CAM = { width: 640, height: 360, hfovDeg: 90, mountHeight: 1.8, mountAhead: 1.2 };
const LIDAR = { channels: 32, azimuthSamples: 1024, range: 80, mountHeight: 1.8, mountAhead: 1.2 };

const C = {
  panel: [18, 21, 27], white: [235, 240, 248], dim: [120, 130, 145], warn: [240, 170, 60],
  bg: [12, 14, 18], ground: [24, 28, 34], drivable: [26, 46, 42],
  camOcc: [70, 200, 230], lidOcc: [80, 210, 130], fused: [250, 200, 80],
  both: [250, 250, 250], neither: [70, 40, 40],
  vehicle: [226, 66, 66], ped: [186, 96, 226], white2: [255, 255, 255],
};
const TAG_COLOR = {
  ground: [58, 62, 66], building: [120, 128, 140], tree: [70, 140, 90],
  vehicle: [200, 60, 60], motorcycle: [180, 80, 40], pedestrian: [190, 110, 210],
};
const colorOfTag = (tag) => {
  if (!tag) return null;
  if (tag.startsWith("bld")) return TAG_COLOR.building;
  if (tag.startsWith("tree")) return TAG_COLOR.tree;
  if (tag === "ground") return TAG_COLOR.ground;
  if (tag.startsWith("vehicle")) return TAG_COLOR.vehicle;
  if (tag.startsWith("pedestrian")) return TAG_COLOR.pedestrian;
  return [150, 150, 150];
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

// ---------- 世界 ----------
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

// ---------- 真值（只用于评分，不参与任何感知分支） ----------
const ch = {};
for (const k of ["drivable", "vehicle", "pedestrian", "building", "tree"]) ch[k] = new Uint8Array(N * N);
const nearRoad = roadSegs, nearBld = buildings.filter((b) => Math.sqrt((b.x - ego.x) ** 2 + (b.z - ego.z) ** 2) < 70);
const nearTree = trees.filter((t) => Math.sqrt((t.x - ego.x) ** 2 + (t.z - ego.z) ** 2) < 60);
const nearAct = actors.filter((a) => Math.sqrt((a.x - ego.x) ** 2 + (a.z - ego.z) ** 2) < 60);
const owner = new Array(N * N).fill(null);
for (let ia = 0; ia < N; ia++) {
  const ahead = cellAhead(ia);
  for (let ir = 0; ir < N; ir++) {
    const right = cellRight(ir), w = egoToWorld(right, ahead), idx = ia * N + ir;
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
const gtOcc = new Uint8Array(N * N);
for (let i = 0; i < N * N; i++) gtOcc[i] = (ch.vehicle[i] || ch.pedestrian[i] || ch.building[i] || ch.tree[i]) ? 1 : 0;

// ---------- 碰撞体（相机与 LiDAR 共用同一份世界几何） ----------
const colliders = new LidarColliderSet();
colliders.addFootprint({ x: 0, z: 0, width: 900, depth: 900, height: 0.2, base: -0.2, tag: "ground" });
for (const b of buildings) colliders.addFootprint({ x: b.x, z: b.z, width: b.width, depth: b.depth, height: b.height, heading: b.heading, tag: "bld" + b.gid });
for (const t of trees) colliders.addCylinder({ x: t.x, z: t.z, radius: 0.9, height: t.height || 6, tag: "tree" + t.gid });
for (const a of actors) colliders.addFootprint({ x: a.x, z: a.z, width: a.kind === "pedestrian" ? 0.6 : a.width, depth: a.kind === "pedestrian" ? 0.6 : a.depth, height: a.kind === "pedestrian" ? 1.7 : 1.5, heading: a.heading, tag: a.id });

// ---------- 1. 相机：逐像素光线投射，生成语义图（替代 Three.js RGB） ----------
console.log("光线投射相机图 ...");
const W = CAM.width, Hh = CAM.height;
const f = W / 2 / Math.tan((CAM.hfovDeg * Math.PI) / 360);
const camX = ego.x + CAM.mountAhead * SIN, camZ = ego.z - CAM.mountAhead * COS, camY = CAM.mountHeight;
const imgTag = new Array(W * Hh);
const imgDepth = new Float32Array(W * Hh);
const camImage = new Canvas(W, Hh, [135, 150, 165]);
const t0 = Date.now();
for (let py = 0; py < Hh; py++) {
  for (let px = 0; px < W; px++) {
    const u = px - W / 2, v = py - Hh / 2;
    // 相机局部 (x=右, y=上, z=前) -> ego 帧 (right, up, ahead)（俯仰 0）
    const rr = u / f, uu = -v / f, aa = 1;
    const n = Math.sqrt(rr * rr + uu * uu + aa * aa);
    const er = rr / n, eu = uu / n, ea = aa / n;
    // ego -> 世界
    const dx = er * COS + ea * SIN, dz = er * SIN - ea * COS, dy = eu;
    const t = colliders.scanRay(camX, camY, camZ, dx, dy, dz, 0.3, 140);
    const i = py * W + px;
    if (t < 0) { imgTag[i] = null; imgDepth[i] = Infinity; continue; }
    imgTag[i] = colliders._bestTag;
    imgDepth[i] = t;
    const hx = camX + t * dx, hy = camY + t * dy, hz = camZ + t * dz;
    const base = colorOfTag(colliders._bestTag) || [150, 150, 150];
    // 用世界坐标的棋盘格给地面加纹理（让画面看得出透视与运动）
    let shade = 1;
    if (colliders._bestTag === "ground") {
      const cell = Math.floor((hx + hz) / 4) % 2 === 0 ? 1 : 0.88;
      shade = cell * (1 - Math.min(0.55, t / 160));
    } else {
      shade = 1 - Math.min(0.4, t / 220);
    }
    camImage.set(px, py, [base[0] * shade, base[1] * shade, base[2] * shade]);
  }
}
// 天空（未命中的像素）
for (let py = 0; py < Hh; py++) for (let px = 0; px < W; px++) {
  const i = py * W + px;
  if (imgTag[i] === null) camImage.set(px, py, [165 - Math.round(py * 0.12), 182 - Math.round(py * 0.1), 200 - Math.round(py * 0.06)]);
}
writeFileSync("out/fusion-camera-image.png", encodePNG(W, Hh, camImage.data));
console.log(`  ${W}x${Hh} = ${W * Hh} 条射线，用时 ${Date.now() - t0} ms`);

// ---------- 2. 相机分支：IPM 只读图像像素 ----------
// 对每个像素反投影到地面平面，取该像素的语义类别写到 BEV 对应格
const camOcc = new Uint8Array(N * N);
const camDrivable = new Uint8Array(N * N);
let ipmPixels = 0;
for (let py = 0; py < Hh; py++) {
  for (let px = 0; px < W; px++) {
    const u = px - W / 2, v = py - Hh / 2;
    if (v >= -1) continue;                     // 地平线以上没有地面交点
    const aheadOff = (-CAM.mountHeight * f) / v;
    const ahead = aheadOff + CAM.mountAhead;
    const right = (u / f) * aheadOff;
    if (Math.abs(right) > HALF || ahead < 0 || ahead > HALF) continue;
    const ir = Math.floor((right + HALF) / BEV.cellM), ia = Math.floor((HALF - ahead) / BEV.cellM);
    if (ir < 0 || ia < 0 || ir >= N || ia >= N) continue;
    ipmPixels++;
    const i = ia * N + ir;
    const tag = imgTag[py * W + px];
    if (tag === null) continue;
    if (tag === "ground") camDrivable[i] = 1;
    else camOcc[i] = 1;
  }
}
console.log(`  IPM 用掉 ${ipmPixels} 个像素`);

// ---------- 3. LiDAR 分支：几何，直接给占据 ----------
const lidar = new LidarSensor(LIDAR);
const scan = lidar.scan({ x: ego.x, z: ego.z, heading: H }, colliders);
const lidOcc = new Uint8Array(N * N);
for (const p of scan.points) {
  const ia = Math.floor((HALF - p.ahead) / BEV.cellM), ir = Math.floor((p.right + HALF) / BEV.cellM);
  if (ia < 0 || ir < 0 || ia >= N || ir >= N) continue;
  if (p.up > 0.3) lidOcc[ia * N + ir] = 1;
}

// ---------- 4. 可观测域 ----------
const camSee = new Uint8Array(N * N);
for (let ia = 0; ia < N; ia++) for (let ir = 0; ir < N; ir++) {
  const right = cellRight(ir), ahead = cellAhead(ia), idx = ia * N + ir;
  const vA = ahead - CAM.mountAhead;
  if (vA <= 0.05) continue;
  if (Math.abs((f * right) / vA) > W / 2 || Math.abs((-CAM.mountHeight * f) / vA) > Hh / 2) continue;
  const w = egoToWorld(right, ahead);
  const nearBlk = nearBld.filter((b) => pointSegDist(w.x, w.z, camX, camZ, b.x, b.z) < 40);
  if (nearBlk.length && segmentBlocked(camX, camZ, w.x, w.z, nearBlk)) continue;
  camSee[idx] = 1;
}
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
const cls = new Uint8Array(N * N);
for (let i = 0; i < N * N; i++) cls[i] = camSee[i] && lidSee[i] ? 3 : camSee[i] ? 1 : lidSee[i] ? 2 : 0;
const anySee = new Uint8Array(N * N);
for (let i = 0; i < N * N; i++) anySee[i] = camSee[i] || lidSee[i] ? 1 : 0;

// ---------- 5. 融合 ----------
const fused = new Uint8Array(N * N);
for (let i = 0; i < N * N; i++) fused[i] = (camSee[i] && camOcc[i]) || (lidSee[i] && lidOcc[i]) ? 1 : 0;

// 融合 v2：跨模态校验——相机可以在 LiDAR 看不见的地方补，但不能在 LiDAR 已确认"空"的地方瞎报
const lidFree = new Uint8Array(N * N);
for (let i = 0; i < N * N; i++) lidFree[i] = lidSee[i] && !lidOcc[i] ? 1 : 0;
const fusedV2 = new Uint8Array(N * N);
for (let i = 0; i < N * N; i++) {
  const camClaim = camSee[i] && camOcc[i] && !lidFree[i];   // LiDAR 说空的地方，拒绝相机的占据主张
  fusedV2[i] = lidOcc[i] || camClaim ? 1 : 0;
}
function prf(pred, gt, mask) {
  let tp = 0, fp = 0, fn = 0;
  for (let i = 0; i < N * N; i++) {
    if (mask && !mask[i]) continue;
    if (pred[i] && gt[i]) tp++; else if (pred[i]) fp++; else if (gt[i]) fn++;
  }
  const p = tp + fp ? tp / (tp + fp) : NaN, r = tp + fn ? tp / (tp + fn) : NaN;
  return { tp, fp, fn, p, r, f1: p + r > 0 && Number.isFinite(p) && Number.isFinite(r) ? (2 * p * r) / (p + r) : NaN };
}
const fmt = (v) => (Number.isFinite(v) ? v.toFixed(3) : "n/a");
const pct = (v) => ((100 * v) / (N * N)).toFixed(1) + "%";

console.log("\n=== 可观测域互补性 ===");
console.log(`  两者都可见 ${pct(count(cls.map((v) => (v === 3 ? 1 : 0))))}   仅相机 ${pct(count(cls.map((v) => (v === 1 ? 1 : 0))))}   仅 LiDAR ${pct(count(cls.map((v) => (v === 2 ? 1 : 0))))}   都看不见 ${pct(count(cls.map((v) => (v === 0 ? 1 : 0))))}`);
console.log("\n=== 占据检测（在\"至少一路可见\"的格子上评；真值=车辆∪行人∪建筑∪树）===");
for (const [name, pred] of [["相机路(IPM from image)", camOcc], ["LiDAR 路(几何)", lidOcc], ["融合 v1: 按可观测域 OR", fused], ["融合 v2: 跨模态校验", fusedV2]]) {
  const m = prf(pred, gtOcc, anySee);
  console.log(`  ${name.padEnd(26)} 精确率 ${fmt(m.p)}  召回率 ${fmt(m.r)}  F1 ${fmt(m.f1)}   (tp ${m.tp} fp ${m.fp} fn ${m.fn})`);
}
const mBoth = prf(camOcc, lidOcc, anySee);
console.log(`\n  两路一致性（在可观测域上）：精确率 ${fmt(mBoth.p)} 召回率 ${fmt(mBoth.r)} F1 ${fmt(mBoth.f1)}`);

// ---------- 6. 面板 ----------
const PANEL = 520, PAD = 10, TITLE = 22;
function newPanel(t, s) { const c = new Canvas(PANEL, PANEL + TITLE + 16, C.panel); c.text(PAD, 4, t, C.white, 2); if (s) c.text(PAD, TITLE - 8, s, C.dim, 1); return c; }
function blitScaled(dst, src, ox, oy, size) {
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const sx = Math.floor((x * src.w) / size), sy = Math.floor((y * src.h) / size);
    const i = (sy * src.w + sx) * 4;
    dst.set(ox + x, oy + y, [src.data[i], src.data[i + 1], src.data[i + 2]]);
  }
}
function px(c, ia, ir, color) { const s = Math.max(1, Math.ceil(PANEL / N)); c.rect(Math.round(ir * (PANEL / N)), Math.round(ia * (PANEL / N)), s, s, color); }
function egoMark(c) { const x = Math.round(PANEL / 2), y = Math.round(PANEL / 2); for (let i = -6; i <= 6; i++) { const w = Math.max(1, Math.round((6 - Math.abs(i)) * 0.55)); for (let j = -w; j <= w; j++) c.set(x + j, y - i, C.white); } }
function occPanel(title, sub, pred, color) {
  const c = newPanel(title, sub);
  for (let ia = 0; ia < N; ia++) for (let ir = 0; ir < N; ir++) px(c, ia, ir, ch.drivable[ia * N + ir] ? C.drivable : C.ground);
  for (let ia = 0; ia < N; ia++) for (let ir = 0; ir < N; ir++) if (pred[ia * N + ir]) px(c, ia, ir, color);
  for (let ia = 0; ia < N; ia++) for (let ir = 0; ir < N; ir++) {
    const i = ia * N + ir;
    if (!gtOcc[i]) continue;
    const edge = (ia === 0 || !gtOcc[i - N]) || (ir === 0 || !gtOcc[i - 1]) || (ia === N - 1 || !gtOcc[i + N]) || (ir === N - 1 || !gtOcc[i + 1]);
    if (edge) px(c, ia, ir, C.white2);
  }
  egoMark(c);
  c.text(PAD, PANEL + TITLE - 4, "WHITE OUTLINE = GT OCCUPANCY", C.dim, 1);
  return c;
}
mkdirSync("out", { recursive: true });
const pCam = newPanel("1 CAMERA IMAGE (RAYCAST)", `640 X 360, FOV 90 | ${W * Hh} RAYS`);
blitScaled(pCam, camImage, 0, TITLE + 16, PANEL);
const panels = {
  cam: pCam,
  ipm: occPanel("2 CAMERA BEV (IPM FROM IMAGE)", "READS PIXELS ONLY, NOT GROUND TRUTH", camOcc, C.camOcc),
  lid: occPanel("3 LIDAR BEV (GEOMETRY)", "32 X 1024 RAYS, HEIGHT > 0.3M", lidOcc, C.lidOcc),
  fused: occPanel("4 FUSED BEV v2", "CROSS-MODAL CHECK: REJECT CAMERA WHERE LIDAR SAYS FREE", fusedV2, C.fused),
};
const pClass = newPanel("5 SENSOR COVERAGE CLASS", "WHITE=BOTH CYAN=CAM BLUE=LIDAR DARK=NEITHER");
for (let ia = 0; ia < N; ia++) for (let ir = 0; ir < N; ir++) {
  const v = cls[ia * N + ir];
  px(pClass, ia, ir, v === 3 ? C.both : v === 1 ? [70, 200, 230] : v === 2 ? [70, 130, 230] : C.neither);
}
egoMark(pClass);
panels.class = pClass;

for (const [k, p] of Object.entries(panels)) writeFileSync(`out/fc-${k}.png`, encodePNG(p.w, p.h, p.data));
const colW = PANEL + PAD * 2, rowH = PANEL + TITLE + 16 + PAD * 2;
const comp = new Canvas(colW * 3, rowH * 2 + 30, [8, 9, 12]);
comp.text(PAD, 8, `FUSION PIPELINE | seed ${snap.seed} ${snap.worldType} t=${snap.simTime.toFixed(1)}s | CAMERA BEV DERIVED FROM IMAGE ONLY`, C.white, 1);
for (const [k, cx, cy] of [["cam", 0, 0], ["ipm", 1, 0], ["lid", 2, 0], ["fused", 0, 1], ["class", 1, 1]])
  comp.blit(panels[k], cx * colW + PAD, 30 + cy * rowH + PAD);
writeFileSync("out/fc-composite.png", encodePNG(comp.w, comp.h, comp.data));
console.log("\n写出: out/fc-*.png 与 out/fc-composite.png");