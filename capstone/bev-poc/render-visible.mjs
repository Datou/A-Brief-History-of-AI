// render-visible.mjs — 只渲染"传感器真的看得见"的 BEV；被遮挡处标为未知，绝不透视
//
// 关键区别（对比之前所有版本）：
//   之前：把 GT 占据整张画出来 —— 等于 X 光透视，任何真实感知系统都做不到
//   现在：每个格子先问"这个传感器能不能观测到它"，能观测才画；被遮挡 → unknown
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { Canvas, encodePNG } from "./png.mjs";
import { LidarColliderSet, LidarSensor } from "../lidar-poc/lidar.js";

const snap = JSON.parse(readFileSync("out/snapshot.json", "utf8"));
const ego = snap.ego;
const H = ego.heading, COS = Math.cos(H), SIN = Math.sin(H);
const worldToEgo = (x, z) => { const dx = x - ego.x, dz = z - ego.z; return { right: dx * COS + dz * SIN, ahead: dx * SIN - dz * COS }; };
const egoToWorld = (r, a) => ({ x: ego.x + r * COS + a * SIN, z: ego.z + r * SIN - a * COS });

// 与参考图一致的浅色主题
const THEME = {
  bg: [247, 248, 250], panel: [255, 255, 255], grid: [222, 228, 235], ring: [205, 214, 226],
  road: [226, 232, 238], lane: [250, 214, 90], ego: [32, 38, 48],
  building: [176, 186, 200], tree: [150, 200, 160], vehicle: [232, 86, 76], ped: [186, 120, 220],
  unknown: [236, 238, 241], unknownHatch: [214, 218, 224],
  text: [40, 46, 56], dim: [130, 140, 155], warn: [225, 130, 40], ok: [40, 170, 110],
};

const CLS = { EMPTY: 0, ROAD: 1, BUILDING: 2, TREE: 3, VEHICLE: 4, PEDESTRIAN: 5 };
const CLASS_COLOR = { 1: THEME.road, 2: THEME.building, 3: THEME.tree, 4: THEME.vehicle, 5: THEME.ped };

// 网格：30m 半径 @ 0.25m（HMI 常见尺度），画到 560px
const R = 30, CELL = 0.25, N = Math.round((R * 2) / CELL);   // 240
const cellRight = (ir) => -R + CELL * (ir + 0.5);
const cellAhead = (ia) => R - CELL * (ia + 0.5);
const ixOf = (right) => Math.floor((right + R) / CELL);
const iyOf = (ahead) => Math.floor((R - ahead) / CELL);
const CAM = { width: 640, height: 360, hfovDeg: 90, mountHeight: 1.8, mountAhead: 1.2 };
const LIDAR = { channels: 32, azimuthSamples: 1024, range: 80, mountHeight: 1.8, mountAhead: 1.2 };
const f = CAM.width / 2 / Math.tan((CAM.hfovDeg * Math.PI) / 360);
const camX = ego.x + CAM.mountAhead * SIN, camZ = ego.z - CAM.mountAhead * COS, camY = CAM.mountHeight;

function pointSegDist(px, pz, ax, az, bx, bz) {
  const vx = bx - ax, vz = bz - az, wx = px - ax, wz = pz - az;
  const L = vx * vx + vz * vz; let t = L > 0 ? (wx * vx + wz * vz) / L : 0;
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
      if (t1 > tMin) tMin = t1; if (t2 < tMax) tMax = t2;
      if (tMin > tMax) { ok = false; break; }
    }
    if (ok && tMin > 0.02 && tMin < 0.995) return true;
  }
  return false;
}

const nodeById = Object.fromEntries(snap.nodes.map((n) => [n.id, n]));
const roadSegs = [];
for (const ed of snap.edges) { const a = nodeById[ed.a], b = nodeById[ed.b]; if (!a || !b) continue;
  if (Math.sqrt(((a.x+b.x)/2-ego.x)**2 + ((a.z+b.z)/2-ego.z)**2) > 60) continue;
  roadSegs.push({ ax: a.x, az: a.z, bx: b.x, bz: b.z, half: ed.width/2 }); }
const buildings = snap.objects.filter((o) => o.type === "building").map((o, i) => ({ x: o.x, z: o.z, width: o.width, depth: o.depth, height: o.height, heading: -(o.rotation || 0), gid: i }));
const trees = snap.objects.filter((o) => o.type === "tree").map((o, i) => ({ x: o.x, z: o.z, r: 1.3, height: o.height || 6, gid: i }));
const actors = [...snap.traffic.map((v) => ({ ...v, kind: "vehicle" })), ...snap.pedestrians.map((v) => ({ ...v, kind: "pedestrian" }))];
const nearBld = buildings.filter((b) => Math.sqrt((b.x-ego.x)**2 + (b.z-ego.z)**2) < 60);
const nearTree = trees.filter((t) => Math.sqrt((t.x-ego.x)**2 + (t.z-ego.z)**2) < 50);
const nearAct = actors.filter((a) => Math.sqrt((a.x-ego.x)**2 + (a.z-ego.z)**2) < 50);

// ---------- 真值类别 + 归属 ----------
const cls = new Uint8Array(N * N);
const owner = new Array(N * N).fill(null);
for (let ia = 0; ia < N; ia++) {
  const ahead = cellAhead(ia);
  for (let ir = 0; ir < N; ir++) {
    const right = cellRight(ir), w = egoToWorld(right, ahead), idx = ia * N + ir;
    let d = Infinity;
    for (const s of roadSegs) { const dd = pointSegDist(w.x, w.z, s.ax, s.az, s.bx, s.bz); if (dd < d) d = dd; }
    if (d <= 6.0) cls[idx] = CLS.ROAD;
    for (const a of nearAct) {
      const aw = a.kind === "pedestrian" ? 0.6 : a.width, ad = a.kind === "pedestrian" ? 0.6 : a.depth;
      if (insideBox(w.x, w.z, a.x, a.z, aw, ad, a.heading)) { cls[idx] = a.kind === "pedestrian" ? CLS.PEDESTRIAN : CLS.VEHICLE; owner[idx] = a.id; }
    }
    for (const b of nearBld) if (insideBox(w.x, w.z, b.x, b.z, b.width, b.depth, b.heading)) { if (!owner[idx]) owner[idx] = "bld" + b.gid; if (cls[idx] === CLS.EMPTY) cls[idx] = CLS.BUILDING; break; }
    if (cls[idx] === CLS.EMPTY) for (const t of nearTree) if ((w.x-t.x)**2 + (w.z-t.z)**2 <= t.r*t.r) { cls[idx] = CLS.TREE; owner[idx] = "tree" + t.gid; break; }
  }
}

// ---------- 传感器可见性（owner/tag 判据，见 render.mjs） ----------
const colliders = new LidarColliderSet();
colliders.addFootprint({ x: 0, z: 0, width: 900, depth: 900, height: 0.2, base: -0.2, tag: "ground" });
for (const b of buildings) colliders.addFootprint({ x: b.x, z: b.z, width: b.width, depth: b.depth, height: b.height, heading: b.heading, tag: "bld" + b.gid });
for (const t of trees) colliders.addCylinder({ x: t.x, z: t.z, radius: 0.9, height: t.height, tag: "tree" + t.gid });
for (const a of actors) colliders.addFootprint({ x: a.x, z: a.z, width: a.kind === "pedestrian" ? 0.6 : a.width, depth: a.kind === "pedestrian" ? 0.6 : a.depth, height: a.kind === "pedestrian" ? 1.7 : 1.5, heading: a.heading, tag: a.id });

console.log("逐格判可见性（表面语义：射线必须到达该格本身）...");
const t0 = Date.now();
const N_CELL = N;
/** 严格表面判据：射线能到达该格附近才算"观测到这一格"；被更近的东西挡住 = 内部/被遮挡 = 未知 */
function cellObserved(colliders, ox, oy, oz, w, i) {
  const vx = w.x - ox, vy = -oy, vz = w.z - oz;
  const L = Math.sqrt(vx * vx + vy * vy + vz * vz);
  const best = colliders.scanRay(ox, oy, oz, vx / L, vy / L, vz / L, 0.4, 80);
  return best <= 0 || best >= L - 0.5;   // 0.5m ≈ 两个格子的容差
}
const camSee = new Uint8Array(N * N);        // 单个前视相机
const camSee4 = new Uint8Array(N * N);       // 4 相机环视（前/左/右/后，各 90 度）
const lidSee = new Uint8Array(N * N);        // LiDAR 表面
const lidX = ego.x + LIDAR.mountAhead * SIN, lidZ = ego.z - LIDAR.mountAhead * COS, lidY = LIDAR.mountHeight;
/** heading 偏移 headingOff 的一个 90 度相机能否看到 ego 帧里的点 */
function camCone(right, ahead, headingOff) {
  const c = Math.cos(-headingOff), s = Math.sin(-headingOff);
  const r2 = right * c - ahead * s;
  const a2 = right * s + ahead * c;
  const vA = a2 - CAM.mountAhead;
  if (vA <= 0.05) return false;
  return Math.abs((f * r2) / vA) <= CAM.width / 2 && Math.abs((-CAM.mountHeight * f) / vA) <= CAM.height / 2;
}
for (let ia = 0; ia < N; ia++) {
  const ahead = cellAhead(ia);
  for (let ir = 0; ir < N; ir++) {
    const right = cellRight(ir), i = ia * N + ir;
    const w = egoToWorld(right, ahead);
    // --- 相机：视锥内 + 未被建筑遮挡 ---
    const inFront = camCone(right, ahead, 0);
    const inRing = inFront || camCone(right, ahead, Math.PI / 2) || camCone(right, ahead, -Math.PI / 2) || camCone(right, ahead, Math.PI);
    if (inFront || inRing) {
      const nearBlk = nearBld.filter((b) => pointSegDist(w.x, w.z, camX, camZ, b.x, b.z) < 40);
      const blocked = nearBlk.length && segmentBlocked(camX, camZ, w.x, w.z, nearBlk);
      if (!blocked) { if (inFront) camSee[i] = 1; if (inRing) camSee4[i] = 1; }
    }
    // --- LiDAR：严格表面判据 ---
    if (Math.sqrt(right * right + ahead * ahead) <= LIDAR.range) {
      if (cellObserved(colliders, lidX, lidY, lidZ, w, i)) lidSee[i] = 1;
    }
  }
}
console.log(`  用时 ${Date.now() - t0} ms`);

const OBS = new Set([CLS.BUILDING, CLS.TREE, CLS.VEHICLE, CLS.PEDESTRIAN]);
function stats(see, name) {
  let visible = 0, hidden = 0, free = 0;
  for (let i = 0; i < N * N; i++) {
    if (OBS.has(cls[i])) { if (see[i]) visible++; else hidden++; }
    else if (see[i]) free++;
  }
  console.log(`  ${name}: 看得见的障碍格 ${visible}  看不见的障碍格 ${hidden}  看得见的空地 ${free}`);
  return { visible, hidden, free };
}
console.log("\n=== 每个传感器能看见 / 看不见多少 ===");
const sCam = stats(camSee, "单前视相机");
const sRing = stats(camSee4, "4 相机环视");
const sLid = stats(lidSee, "LiDAR 表面");
const both4 = new Uint8Array(N * N);
for (let i = 0; i < N * N; i++) both4[i] = camSee4[i] || lidSee[i] ? 1 : 0;
const sBoth4 = stats(both4, "4 相机 + LiDAR");
const both = new Uint8Array(N * N);
for (let i = 0; i < N * N; i++) both[i] = camSee[i] || lidSee[i] ? 1 : 0;
const sBoth = stats(both, "融合");

// ---------- 渲染 ----------
const PANEL = 520, PAD = 10, TITLE = 24;
function newPanel(t, s) { const c = new Canvas(PANEL, PANEL + TITLE + 30, THEME.bg); c.text(PAD, 4, t, THEME.text, 2); if (s) c.text(PAD, TITLE - 8, s, THEME.dim, 1); return c; }
const sc = PANEL / (R * 2);
const sx = (right) => PANEL / 2 + right * sc;
const sy = (ahead) => TITLE + 18 + PANEL / 2 - ahead * sc;

function drawBev(c, see, showHiddenTruth) {
  // 底：道路
  for (let ia = 0; ia < N; ia++) for (let ir = 0; ir < N; ir++) {
    const i = ia * N + ir;
    const px = Math.round(ir * (PANEL / N)), py = Math.round(TITLE + 18 + ia * (PANEL / N));
    const w = Math.max(1, Math.ceil(PANEL / N));
    if (cls[i] === CLS.ROAD) c.rect(px, py, w, w, THEME.road);
  }
  // 距离环 + 网格
  for (let rr = 10; rr <= R; rr += 10) {
    for (let a = 0; a < 720; a++) {
      const t = (a / 720) * Math.PI * 2;
      c.set(Math.round(sx(Math.sin(t) * rr)), Math.round(sy(Math.cos(t) * rr)), THEME.ring);
    }
  }
  for (let g = -R; g <= R; g += 10) {
    for (let v = -R; v <= R; v += 0.25) { c.set(Math.round(sx(g)), Math.round(sy(v)), THEME.grid); c.set(Math.round(sx(v)), Math.round(sy(g)), THEME.grid); }
  }
  // 物体：只有"看得见"才画；被遮挡的画成 unknown（斜纹），绝不显示它是什么
  for (let ia = 0; ia < N; ia++) for (let ir = 0; ir < N; ir++) {
    const i = ia * N + ir;
    if (!OBS.has(cls[i])) continue;
    const px = Math.round(ir * (PANEL / N)), py = Math.round(TITLE + 18 + ia * (PANEL / N));
    const w = Math.max(1, Math.ceil(PANEL / N));
    if (see[i]) c.rect(px, py, w, w, CLASS_COLOR[cls[i]]);
    else if (showHiddenTruth) c.rect(px, py, w, w, THEME.warn);
    else if (ia % 2 === ir % 2) c.rect(px, py, w, w, THEME.unknownHatch);
  }
  // 自车
  const ex = Math.round(sx(0)), ey = Math.round(sy(0));
  for (let i = -9; i <= 9; i++) { const w2 = Math.max(1, Math.round((9 - Math.abs(i)) * 0.5)); for (let j = -w2; j <= w2; j++) c.set(ex + j, ey - i, THEME.ego); }
  c.text(PAD, PANEL + TITLE + 6, `RINGS 10M | RANGE ${R}M | CELL ${CELL}M`, THEME.dim, 1);
  return c;
}

mkdirSync("out", { recursive: true });
const panels = {
  cam: drawBev(newPanel("A FRONT CAMERA (90 DEG)", "ONLY WHAT IT CAN SEE; OCCLUDED = UNKNOWN"), camSee, false),
  ring: drawBev(newPanel("B FOUR CAMERAS (RING)", "FRONT/LEFT/RIGHT/REAR, EACH 90 DEG"), camSee4, false),
  lid: drawBev(newPanel("C LIDAR SURFACES ONLY", "A CELL COUNTS ONLY IF THE RAY REACHES IT"), lidSee, false),
  fused: drawBev(newPanel("D FUSION (4 CAMS + LIDAR)", "UNION OF WHAT IS OBSERVED"), both4, false),
  truth: drawBev(newPanel("D TRUTH (JUDGE ONLY)", "ORANGE = REAL OBJECT THE SENSORS CANNOT SEE"), both, true),
};
for (const [k, p] of Object.entries(panels)) writeFileSync(`out/vis-${k}.png`, encodePNG(p.w, p.h, p.data));
// 位置标注（在每张图上加一段说明）
const note = [
  `CAMERA: ${sCam.visible} VISIBLE / ${sCam.hidden} HIDDEN OBSTACLE CELLS`,
  `LIDAR:  ${sLid.visible} VISIBLE / ${sLid.hidden} HIDDEN OBSTACLE CELLS`,
  `FUSED:  ${sBoth.visible} VISIBLE / ${sBoth.hidden} HIDDEN OBSTACLE CELLS`,
];
const colW = PANEL + PAD * 2, rowH = PANEL + TITLE + 30 + PAD * 2;
const comp = new Canvas(colW * 2, rowH * 2 + 56, [235, 238, 242]);
comp.text(PAD, 8, "BEV FROM THE SENSOR'S POINT OF VIEW - OCCLUDED STAYS UNKNOWN", THEME.text, 2);
note.forEach((n, i) => comp.text(PAD, 30 + i * 10, n, THEME.dim, 1));
for (const [k, cx, cy] of [["cam", 0, 0], ["ring", 1, 0], ["lid", 0, 1], ["fused", 1, 1]])
  comp.blit(panels[k], cx * colW + PAD, 62 + cy * rowH + PAD);
writeFileSync("out/vis-composite.png", encodePNG(comp.w, comp.h, comp.data));
console.log("\n写出: out/vis-*.png 与 out/vis-composite.png");
