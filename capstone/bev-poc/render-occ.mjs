// render-occ.mjs — 按 FSD / Occ3D 的做法渲染"三维占用"而不是平面 BEV
//
// 依据：
//  * Tesla Occupancy Network（AI Day 2022）：8 摄像头 -> 体积占用（Volume Outputs），
//    明确说"相比 BEV，占用网络让自动驾驶对可行驶空间有了进一步的理解"。
//  * Occ3D（NeurIPS 2023）：dense, **visibility-aware** labels，三态 occupied/free/unknown，
//    流程 = voxel densification + occlusion reasoning + image-guided voxel refinement。
// 本脚本用真实仿真状态生成占用体素 + 可见性标签，并渲染成图。
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { Canvas, encodePNG } from "./png.mjs";
import { LidarColliderSet, LidarSensor } from "../lidar-poc/lidar.js";

const snap = JSON.parse(readFileSync("out/snapshot.json", "utf8"));
const ego = snap.ego;
const H = ego.heading, COS = Math.cos(H), SIN = Math.sin(H);
const worldToEgo = (x, z) => { const dx = x - ego.x, dz = z - ego.z; return { right: dx * COS + dz * SIN, ahead: dx * SIN - dz * COS }; };
const egoToWorld = (r, a) => ({ x: ego.x + r * COS + a * SIN, z: ego.z + r * SIN - a * COS });

// ---- 体素规格（我们自己的选择，量级对齐工业界；语义对齐 Occ3D）----
const VOX = { rangeXY: 40, cell: 0.4, zMin: -1.0, zMax: 5.4 };
const NX = Math.round((VOX.rangeXY * 2) / VOX.cell);          // 200
const NZ = Math.round((VOX.zMax - VOX.zMin) / VOX.cell);       // 16
const voxIndex = (ix, iy, iz) => (iz * NX + iy) * NX + ix;
const ixOf = (right) => Math.floor((right + VOX.rangeXY) / VOX.cell);
const iyOf = (ahead) => Math.floor((VOX.rangeXY - ahead) / VOX.cell);   // iy 0 = 最前方
const izOf = (up) => Math.floor((up - VOX.zMin) / VOX.cell);
const rightOf = (ix) => -VOX.rangeXY + VOX.cell * (ix + 0.5);
const aheadOf = (iy) => VOX.rangeXY - VOX.cell * (iy + 0.5);
const upOf = (iz) => VOX.zMin + VOX.cell * (iz + 0.5);

// 类别（对齐 Occ3D 的 occupied/free/unknown 三态 + 语义子类）
const CLS = { EMPTY: 0, ROAD: 1, SIDEWALK: 2, BUILDING: 3, TREE: 4, VEHICLE: 5, PEDESTRIAN: 6 };
const CLASS_NAME = { 1: "ROAD", 2: "SIDEWALK", 3: "BUILDING", 4: "TREE", 5: "VEHICLE", 6: "PEDESTRIAN" };
const CLASS_COLOR = {
  1: [46, 66, 60], 2: [92, 96, 88], 3: [150, 156, 168],
  4: [70, 150, 96], 5: [226, 66, 66], 6: [200, 110, 226],
};
// 三态（Occ3D 语义）
const ST = { UNKNOWN: 0, FREE: 1, OCCUPIED: 2 };

const voxClass = new Uint8Array(NX * NX * NZ);
const voxState = new Uint8Array(NX * NX * NZ);

// ---------- 世界 ----------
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
const nodeById = Object.fromEntries(snap.nodes.map((n) => [n.id, n]));
const roadSegs = [];
for (const ed of snap.edges) {
  const a = nodeById[ed.a], b = nodeById[ed.b];
  if (!a || !b) continue;
  if (Math.sqrt(((a.x + b.x) / 2 - ego.x) ** 2 + ((a.z + b.z) / 2 - ego.z) ** 2) > 110) continue;
  roadSegs.push({ ax: a.x, az: a.z, bx: b.x, bz: b.z, half: ed.width / 2 });
}
const buildings = snap.objects.filter((o) => o.type === "building").map((o, i) => ({ x: o.x, z: o.z, width: o.width, depth: o.depth, height: o.height, heading: -(o.rotation || 0), gid: i }));
const trees = snap.objects.filter((o) => o.type === "tree").map((o, i) => ({ x: o.x, z: o.z, r: 1.3, height: o.height || 6, gid: i }));
const actors = [...snap.traffic.map((v) => ({ ...v, kind: "vehicle" })), ...snap.pedestrians.map((v) => ({ ...v, kind: "pedestrian" }))];
const nearRoad = roadSegs;
const nearBld = buildings.filter((b) => Math.sqrt((b.x - ego.x) ** 2 + (b.z - ego.z) ** 2) < 70);
const nearTree = trees.filter((t) => Math.sqrt((t.x - ego.x) ** 2 + (t.z - ego.z) ** 2) < 60);
const nearAct = actors.filter((a) => Math.sqrt((a.x - ego.x) ** 2 + (a.z - ego.z) ** 2) < 60);

// ---------- 用真实世界几何填充体素 ----------
console.log("填充体素 ...");
const t0 = Date.now();
for (let iy = 0; iy < NX; iy++) {
  const ahead = aheadOf(iy);
  for (let ix = 0; ix < NX; ix++) {
    const right = rightOf(ix);
    const w = egoToWorld(right, ahead);
    // 地面层：道路 / 人行道
    let dRoad = Infinity;
    for (const s of nearRoad) { const d = pointSegDist(w.x, w.z, s.ax, s.az, s.bx, s.bz); if (d < dRoad) dRoad = d; }
    const base = dRoad <= 6.0 ? CLS.ROAD : CLS.SIDEWALK;
    const baseTop = dRoad <= 6.0 ? 0.2 : 0.3;
    for (let iz = 0; iz < NZ; iz++) {
      const up = upOf(iz);
      if (up <= baseTop) voxClass[voxIndex(ix, iy, iz)] = base;
    }
    // 建筑
    for (const b of nearBld) {
      if (insideBox(w.x, w.z, b.x, b.z, b.width, b.depth, b.heading)) {
        const top = Math.min(VOX.zMax, b.height);
        for (let iz = 0; iz < NZ; iz++) { const up = upOf(iz); if (up <= top) voxClass[voxIndex(ix, iy, iz)] = CLS.BUILDING; }
        break;
      }
    }
    // 树
    for (const t of nearTree) {
      if ((w.x - t.x) ** 2 + (w.z - t.z) ** 2 <= t.r * t.r) {
        const top = Math.min(VOX.zMax, t.height);
        for (let iz = 0; iz < NZ; iz++) { const up = upOf(iz); if (up <= top) voxClass[voxIndex(ix, iy, iz)] = CLS.TREE; }
        break;
      }
    }
    // 动态物体
    for (const a of nearAct) {
      const aw = a.kind === "pedestrian" ? 0.6 : a.width, ad = a.kind === "pedestrian" ? 0.6 : a.depth;
      const ah = a.kind === "pedestrian" ? 1.7 : 1.5;
      if (insideBox(w.x, w.z, a.x, a.z, aw, ad, a.heading)) {
        for (let iz = 0; iz < NZ; iz++) { const up = upOf(iz); if (up <= ah) voxClass[voxIndex(ix, iy, iz)] = a.kind === "pedestrian" ? CLS.PEDESTRIAN : CLS.VEHICLE; }
      }
    }
  }
}
console.log(`  ${NX}x${NX}x${NZ} = ${NX * NX * NZ} 体素，用时 ${Date.now() - t0} ms`);

// ---------- 可见性推断（Occ3D 的 occlusion reasoning 简化版）----------
console.log("可见性推断 ...");
const colliders = new LidarColliderSet();
colliders.addFootprint({ x: 0, z: 0, width: 900, depth: 900, height: 0.2, base: -0.2, tag: "ground" });
for (const b of buildings) colliders.addFootprint({ x: b.x, z: b.z, width: b.width, depth: b.depth, height: b.height, heading: b.heading, tag: "bld" + b.gid });
for (const t of trees) colliders.addCylinder({ x: t.x, z: t.z, radius: 0.9, height: t.height, tag: "tree" + t.gid });
for (const a of actors) colliders.addFootprint({ x: a.x, z: a.z, width: a.kind === "pedestrian" ? 0.6 : a.width, depth: a.kind === "pedestrian" ? 0.6 : a.depth, height: a.kind === "pedestrian" ? 1.7 : 1.5, heading: a.heading, tag: a.id });

const CAM = { width: 640, height: 360, hfovDeg: 90, mountHeight: 1.8, mountAhead: 1.2 };
const LIDAR = { range: 80, mountHeight: 1.8, mountAhead: 1.2 };
const f = CAM.width / 2 / Math.tan((CAM.hfovDeg * Math.PI) / 360);
const camX = ego.x + CAM.mountAhead * SIN, camZ = ego.z - CAM.mountAhead * COS, camY = CAM.mountHeight;
const lidX = ego.x + LIDAR.mountAhead * SIN, lidZ = ego.z - LIDAR.mountAhead * COS, lidY = LIDAR.mountHeight;

// 每列(ix,iy)一次：LiDAR 射线打到的高度 + 相机是否看得见该列地面
const colLidTop = new Float32Array(NX * NX).fill(-99);   // LiDAR 在该列能"看穿"到的高度上限
const colCamSee = new Uint8Array(NX * NX);
const t1 = Date.now();
for (let iy = 0; iy < NX; iy++) {
  const ahead = aheadOf(iy);
  for (let ix = 0; ix < NX; ix++) {
    const right = rightOf(ix);
    if (Math.sqrt(right * right + ahead * ahead) > LIDAR.range) continue;
    const w = egoToWorld(right, ahead);
    // LiDAR：朝该列 1.0m 高处打一条射线，命中点高度决定该列低处是否被遮挡
    const dirX = w.x - lidX, dirY = 1.0 - lidY, dirZ = w.z - lidZ;
    const L1 = Math.sqrt(dirX * dirX + dirY * dirY + dirZ * dirZ);
    const hit = colliders.scanRay(lidX, lidY, lidZ, dirX / L1, dirY / L1, dirZ / L1, 0.3, LIDAR.range);
    let top = VOX.zMax;
    if (hit > 0) {
      const hy = lidY + hit * (dirY / L1);
      top = hy;                                   // 射线上方被挡
    }
    // 若该列自己就是被命中的物体，则它自身可见
    const own = voxClass[voxIndex(ix, iy, izOf(0.5))];
    if (own !== CLS.EMPTY) {
      // 有物体：只要第一个命中就是它自己/或射线到达，就认为可见
      top = Math.max(top, 1.0, own === CLS.BUILDING ? 5.4 : 1.7);
    }
    colLidTop[iy * NX + ix] = top;
    // 相机：投影该列 1.0m 高点
    const vA = ahead - CAM.mountAhead;
    if (vA > 0.05) {
      const Z = vA, Y = 1.0 - camY, u = (f * right) / Z, v = (f * Y) / Z;
      if (Math.abs(u) <= CAM.width / 2 && Math.abs(v) <= CAM.height / 2) colCamSee[iy * NX + ix] = 1;
    }
  }
}
console.log(`  用时 ${Date.now() - t1} ms`);

// 三态赋值：occupied（有类别）/ free（空且该高度被观测到）/ unknown（其余）
let cOcc = 0, cFree = 0, cUnk = 0;
for (let iy = 0; iy < NX; iy++) {
  for (let ix = 0; ix < NX; ix++) {
    const lidTop = colLidTop[iy * NX + ix];
    const camSee = colCamSee[iy * NX + ix];
    for (let iz = 0; iz < NZ; iz++) {
      const idx = voxIndex(ix, iy, iz);
      const up = upOf(iz);
      if (voxClass[idx] !== CLS.EMPTY) { voxState[idx] = ST.OCCUPIED; cOcc++; }
      else if ((lidTop > -90 && up <= lidTop) || (camSee && up <= 1.5)) { voxState[idx] = ST.FREE; cFree++; }
      else { voxState[idx] = ST.UNKNOWN; cUnk++; }
    }
  }
}
const total = NX * NX * NZ;
console.log(`\n=== Occ3D 三态统计（${total} 体素）===`);
console.log(`  occupied ${cOcc}  ${(100 * cOcc / total).toFixed(1)}%`);
console.log(`  free     ${cFree}  ${(100 * cFree / total).toFixed(1)}%`);
console.log(`  unknown  ${cUnk}  ${(100 * cUnk / total).toFixed(1)}%   <- Occ3D 用 visibility mask 把这些排除出评分`);
console.log("\n=== 各类别体素 === ");
for (const c of [1, 2, 3, 4, 5, 6]) {
  let n = 0;
  for (let i = 0; i < total; i++) if (voxClass[i] === c) n++;
  console.log(`  ${CLASS_NAME[c].padEnd(11)} ${String(n).padStart(7)}  占已占据体素 ${(100 * n / cOcc).toFixed(1)}%`);
}

// ---------- 渲染 ----------
const PANEL = 560, PAD = 10, TITLE = 24;
function newPanel(t, s) { const c = new Canvas(PANEL, PANEL + TITLE + 18, [16, 18, 23]); c.text(PAD, 4, t, [235, 240, 248], 2); if (s) c.text(PAD, TITLE - 8, s, [120, 130, 145], 1); return c; }

// 面板 1：等轴测三维占用（每 1m 一柱）
function panel3D() {
  const c = newPanel("1 OCCUPANCY VOLUME (FSD-STYLE)", `${NX}x${NX}x${NZ} VOXELS @ ${VOX.cell}M | PILLARS 1M | HEIGHT CLAMPED 5.4M`);
  const G = 1;                       // 每柱 1m
  const n = Math.round(VOX.rangeXY * 2 / G);
  const cols = [];
  for (let gy = 0; gy < n; gy++) {
    const ahead = VOX.rangeXY - G * (gy + 0.5);
    for (let gx = 0; gx < n; gx++) {
      const right = -VOX.rangeXY + G * (gx + 0.5);
      let top = 0, cls = CLS.EMPTY;
      for (let iz = NZ - 1; iz >= 0; iz--) {
        const ix = ixOf(right), iy = iyOf(ahead);
        if (ix < 0 || iy < 0 || ix >= NX || iy >= NX) break;
        const v = voxClass[voxIndex(ix, iy, iz)];
        if (v !== CLS.EMPTY) { top = upOf(iz) + VOX.cell / 2; cls = v; break; }
      }
      if (top <= 0.35) continue;      // 只有地面，不画柱子
      cols.push({ right, ahead, top, cls });
    }
  }
  // 画家算法：远的先画（right+ahead 小 = 屏幕上方 = 远）
  cols.sort((a, b) => (a.right + a.ahead) - (b.right + b.ahead));
  const cx = PANEL / 2 - 10, cy = TITLE + 18 + PANEL * 0.34;
  const kx = 2.6, ky = 2.0, kz = 5.2;   // 缩放收到能放下整个 80m x 80m
  const drawCol = (col, bright) => {
    const sx = cx + (col.right - col.ahead) * kx;
    const gy = cy + (col.right + col.ahead) * ky;
    const ty = gy - col.top * kz;
    const [r, g, b] = CLASS_COLOR[col.cls];
    for (let y = Math.max(TITLE + 18, Math.round(ty)); y <= Math.min(PANEL + TITLE + 18, Math.round(gy)); y++) {
      const tt = (y - ty) / Math.max(1, gy - ty);
      const shade = (1 - 0.45 * tt) * bright;
      for (let dx = -2; dx <= 2; dx++) c.set(Math.round(sx) + dx, y, [r * shade, g * shade, b * shade]);
    }
    for (let dx = -2; dx <= 2; dx++) for (let dy = -1; dy <= 1; dy++)
      c.set(Math.round(sx) + dx, Math.round(ty) + dy, [Math.min(255, r * 1.25 * bright), Math.min(255, g * 1.25 * bright), Math.min(255, b * 1.25 * bright)]);
  };
  // 先画静态（调暗，让动态物体不被淹没），再画动态（全亮）——工业 HMI 的做法
  for (const col of cols) if (col.cls === CLS.BUILDING || col.cls === CLS.TREE) drawCol(col, 0.5);
  for (const col of cols) if (col.cls === CLS.VEHICLE || col.cls === CLS.PEDESTRIAN) drawCol(col, 1.0);
  // 自车
  const ex = cx, ey = cy;
  for (let i = -8; i <= 8; i++) { const w = Math.max(1, Math.round((8 - Math.abs(i)) * 0.5)); for (let j = -w; j <= w; j++) c.set(ex + j, ey - i - 2, [255, 255, 255]); }
  let dy = 0; for (const col of cols) if (col.cls === CLS.VEHICLE || col.cls === CLS.PEDESTRIAN) dy++;
  console.log(`  三维面板: ${cols.length} 根柱子（其中动态 ${dy} 根）`);
  c.text(PAD, PANEL + TITLE + 2, `PILLARS ${cols.length} (STATIC DIMMED) | DYNAMIC PILLARS ${dy} DRAWN ON TOP`, [120, 130, 145], 1);
  return c;
}

// 面板 2：高度图（俯视）
function panelHeight() {
  const c = newPanel("2 BEV HEIGHT MAP", "COLOUR = HIGHEST OCCUPIED VOXEL (0-5.4M)");
  const S = 200;
  for (let iy = 0; iy < S; iy++) {
    for (let ix = 0; ix < S; ix++) {
      const right = -VOX.rangeXY + (VOX.rangeXY * 2 * (ix + 0.5)) / S;
      const ahead = VOX.rangeXY - (VOX.rangeXY * 2 * (iy + 0.5)) / S;
      const vix = ixOf(right), viy = iyOf(ahead);
      let top = 0;
      for (let iz = NZ - 1; iz >= 0; iz--) { if (voxClass[voxIndex(vix, viy, iz)] !== CLS.EMPTY) { top = upOf(iz); break; } }
      const t = Math.max(0, Math.min(1, top / 5.4));
      const col = top < 0.05 ? [18, 22, 28] : [40 + 200 * t, 90 + 120 * (1 - Math.abs(t - 0.4) * 2), 220 - 180 * t];
      const px = Math.round((ix * PANEL) / S), py = Math.round(TITLE + 18 + (iy * PANEL) / S);
      c.rect(px, py, Math.max(1, Math.ceil(PANEL / S)), Math.max(1, Math.ceil(PANEL / S)), col);
    }
  }
  const ex = Math.round(PANEL / 2), ey = Math.round(TITLE + 18 + PANEL / 2);
  for (let i = -6; i <= 6; i++) { const w = Math.max(1, Math.round((6 - Math.abs(i)) * 0.55)); for (let j = -w; j <= w; j++) c.set(ex + j, ey - i, [255, 255, 255]); }
  c.text(PAD, PANEL + TITLE + 2, "VERTICAL STRUCTURES STAND OUT FROM FLAT ROAD", [120, 130, 145], 1);
  return c;
}

// 面板 3：三态可见性（Occ3D 语义）
function panelStates() {
  const c = newPanel("3 OCC3D-STYLE LABEL STATES", "OCCUPIED / FREE / UNKNOWN (UNKNOWN = NOT OBSERVED)");
  const S = 200;
  for (let iy = 0; iy < S; iy++) {
    for (let ix = 0; ix < S; ix++) {
      const right = -VOX.rangeXY + (VOX.rangeXY * 2 * (ix + 0.5)) / S;
      const ahead = VOX.rangeXY - (VOX.rangeXY * 2 * (iy + 0.5)) / S;
      const vix = ixOf(right), viy = iyOf(ahead);
      const iz = izOf(1.0);
      const st = voxState[voxIndex(vix, viy, iz)];
      const col = st === ST.OCCUPIED ? [226, 66, 66] : st === ST.FREE ? [70, 200, 130] : [58, 44, 44];
      const px = Math.round((ix * PANEL) / S), py = Math.round(TITLE + 18 + (iy * PANEL) / S);
      c.rect(px, py, Math.max(1, Math.ceil(PANEL / S)), Math.max(1, Math.ceil(PANEL / S)), col);
    }
  }
  const ex = Math.round(PANEL / 2), ey = Math.round(TITLE + 18 + PANEL / 2);
  for (let i = -6; i <= 6; i++) { const w = Math.max(1, Math.round((6 - Math.abs(i)) * 0.55)); for (let j = -w; j <= w; j++) c.set(ex + j, ey - i, [255, 255, 255]); }
  let x = PAD, y = PANEL + TITLE - 12;
  for (const [col, label] of [[[226, 66, 66], "OCCUPIED"], [[70, 200, 130], "FREE"], [[58, 44, 44], "UNKNOWN"]]) {
    c.rect(x, y, 8, 8, col); c.text(x + 11, y + 1, label, [220, 226, 235], 1);
    x += 11 + c.textWidth(label, 1) + 10;
  }
  return c;
}

// 面板 4：2m 以下语义切片（传统 BEV 检测视角）
function panelSlice() {
  const c = newPanel("4 SEMANTIC SLICE 0-2M", "WHAT A CLASSIC BEV DETECTOR SEES (FLAT)");
  const S = 200;
  for (let iy = 0; iy < S; iy++) {
    for (let ix = 0; ix < S; ix++) {
      const right = -VOX.rangeXY + (VOX.rangeXY * 2 * (ix + 0.5)) / S;
      const ahead = VOX.rangeXY - (VOX.rangeXY * 2 * (iy + 0.5)) / S;
      const vix = ixOf(right), viy = iyOf(ahead);
      let best = CLS.EMPTY;
      for (let iz = 0; iz < NZ; iz++) {
        if (upOf(iz) > 2.0) break;
        const v = voxClass[voxIndex(vix, viy, iz)];
        if (v === CLS.VEHICLE || v === CLS.PEDESTRIAN) { best = v; break; }
        if (v !== CLS.EMPTY && best === CLS.EMPTY) best = v;
      }
      const col = best === CLS.EMPTY ? [18, 22, 28] : CLASS_COLOR[best];
      const px = Math.round((ix * PANEL) / S), py = Math.round(TITLE + 18 + (iy * PANEL) / S);
      c.rect(px, py, Math.max(1, Math.ceil(PANEL / S)), Math.max(1, Math.ceil(PANEL / S)), col);
    }
  }
  const ex = Math.round(PANEL / 2), ey = Math.round(TITLE + 18 + PANEL / 2);
  for (let i = -6; i <= 6; i++) { const w = Math.max(1, Math.round((6 - Math.abs(i)) * 0.55)); for (let j = -w; j <= w; j++) c.set(ex + j, ey - i, [255, 255, 255]); }
  let x = PAD, y = PANEL + TITLE - 12;
  for (const cl of [1, 2, 3, 4, 5, 6]) {
    const label = CLASS_NAME[cl];
    c.rect(x, y, 8, 8, CLASS_COLOR[cl]); c.text(x + 11, y + 1, label, [220, 226, 235], 1);
    x += 11 + c.textWidth(label, 1) + 8;
    if (x > PANEL - 100) { x = PAD; y += 12; }
  }
  return c;
}

mkdirSync("out", { recursive: true });
const panels = { p3d: panel3D(), height: panelHeight(), states: panelStates(), slice: panelSlice() };
for (const [k, p] of Object.entries(panels)) writeFileSync(`out/occ-${k}.png`, encodePNG(p.w, p.h, p.data));
const colW = PANEL + PAD * 2, rowH = PANEL + TITLE + 18 + PAD * 2;
const comp = new Canvas(colW * 2, rowH * 2 + 34, [8, 9, 12]);
comp.text(PAD, 8, `OCCUPANCY (FSD-STYLE VOLUME + OCC3D-STYLE LABELS) | seed ${snap.seed} | t=${snap.simTime.toFixed(1)}s | EGO ${(ego.speed * 3.6).toFixed(0)} KM/H | UNKNOWN ${(100 * cUnk / total).toFixed(1)}%`, [235, 240, 248], 1);
comp.blit(panels.p3d, 0 * colW + PAD, 34 + 0 * rowH + PAD);
comp.blit(panels.height, 1 * colW + PAD, 34 + 0 * rowH + PAD);
comp.blit(panels.states, 0 * colW + PAD, 34 + 1 * rowH + PAD);
comp.blit(panels.slice, 1 * colW + PAD, 34 + 1 * rowH + PAD);
writeFileSync("out/occ-composite.png", encodePNG(comp.w, comp.h, comp.data));
console.log("\n写出: out/occ-*.png 与 out/occ-composite.png");