// fusion-lss.mjs — 按文献路线重做融合：
//   * BEVDepth (AAAI 2023)：相机分支必须有"可靠深度"，用 LiDAR 做显式深度监督
//   * BEVFusion (ICRA 2023)：在共享 BEV 空间融合，而不是点级/决策级
// 对比：IPM(无深度) vs LSS(LiDAR 监督深度) vs LSS(真值深度上界) vs LiDAR vs BEV 空间融合
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { Canvas, encodePNG } from "./png.mjs";
import { LidarColliderSet, LidarSensor } from "../lidar-poc/lidar.js";

const snap = JSON.parse(readFileSync("out/snapshot.json", "utf8"));
const ego = snap.ego;
const H = ego.heading, COS = Math.cos(H), SIN = Math.sin(H);
const worldToEgo = (x, z) => { const dx = x - ego.x, dz = z - ego.z; return { right: dx * COS + dz * SIN, ahead: dx * SIN - dz * COS }; };
const egoToWorld = (r, a) => ({ x: ego.x + r * COS + a * SIN, z: ego.z + r * SIN - a * COS });

const BEV = { sizeM: 80, cellM: 0.4 };           // 与占用版本一致的体素尺度
const N = Math.round(BEV.sizeM / BEV.cellM);      // 200
const HALF = BEV.sizeM / 2;
const cellRight = (ir) => -HALF + BEV.cellM * (ir + 0.5);
const cellAhead = (ia) => HALF - BEV.cellM * (ia + 0.5);
const CAM = { width: 640, height: 360, hfovDeg: 90, mountHeight: 1.8, mountAhead: 1.2 };
const LIDAR = { channels: 32, azimuthSamples: 1024, range: 80, mountHeight: 1.8, mountAhead: 1.2 };
const W = CAM.width, Hh = CAM.height;
const f = W / 2 / Math.tan((CAM.hfovDeg * Math.PI) / 360);
const camX = ego.x + CAM.mountAhead * SIN, camZ = ego.z - CAM.mountAhead * COS, camY = CAM.mountHeight;

const CLS = { SKY: 0, GROUND: 1, BUILDING: 2, TREE: 3, VEHICLE: 4, PEDESTRIAN: 5 };
const CLASS_COLOR = { 1: [40, 60, 55], 2: [150, 156, 168], 3: [70, 150, 96], 4: [226, 66, 66], 5: [200, 110, 226] };
const OBSTACLE = new Set([CLS.BUILDING, CLS.TREE, CLS.VEHICLE, CLS.PEDESTRIAN]);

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

// ---------- 真值（仅评分用） ----------
const gtOcc = new Uint8Array(N * N);
for (let ia = 0; ia < N; ia++) {
  const ahead = cellAhead(ia);
  for (let ir = 0; ir < N; ir++) {
    const right = cellRight(ir), w = egoToWorld(right, ahead), idx = ia * N + ir;
    let d = Infinity;
    for (const s of nearRoad) { const dd = pointSegDist(w.x, w.z, s.ax, s.az, s.bx, s.bz); if (dd < d) d = dd; }
    if (d <= 6.0) continue;
    for (const a of nearAct) {
      const aw = a.kind === "pedestrian" ? 0.6 : a.width, ad = a.kind === "pedestrian" ? 0.6 : a.depth;
      if (insideBox(w.x, w.z, a.x, a.z, aw, ad, a.heading)) { gtOcc[idx] = 1; break; }
    }
    if (gtOcc[idx]) continue;
    for (const b of nearBld) if (insideBox(w.x, w.z, b.x, b.z, b.width, b.depth, b.heading)) { gtOcc[idx] = 1; break; }
    if (gtOcc[idx]) continue;
    for (const t of nearTree) if ((w.x - t.x) ** 2 + (w.z - t.z) ** 2 <= t.r * t.r) { gtOcc[idx] = 1; break; }
  }
}
const count = (a) => a.reduce((s, v) => s + v, 0);

// ---------- 世界几何（相机与 LiDAR 共用） ----------
const colliders = new LidarColliderSet();
colliders.addFootprint({ x: 0, z: 0, width: 900, depth: 900, height: 0.2, base: -0.2, tag: "ground" });
for (const b of buildings) colliders.addFootprint({ x: b.x, z: b.z, width: b.width, depth: b.depth, height: b.height, heading: b.heading, tag: "bld" + b.gid });
for (const t of trees) colliders.addCylinder({ x: t.x, z: t.z, radius: 0.9, height: t.height, tag: "tree" + t.gid });
for (const a of actors) colliders.addFootprint({ x: a.x, z: a.z, width: a.kind === "pedestrian" ? 0.6 : a.width, depth: a.kind === "pedestrian" ? 0.6 : a.depth, height: a.kind === "pedestrian" ? 1.7 : 1.5, heading: a.heading, tag: a.id });

console.log("1) 光线投射相机图（记录每像素类别与深度）...");
const pxCls = new Uint8Array(W * Hh);
const pxDepth = new Float32Array(W * Hh).fill(-1);
const pxDirCam = new Float32Array(W * Hh * 3);      // 相机局部方向（未归一化）
const camImage = new Canvas(W, Hh, [135, 150, 165]);
const t0 = Date.now();
for (let py = 0; py < Hh; py++) {
  for (let px = 0; px < W; px++) {
    const u = px - W / 2, v = py - Hh / 2;
    const rr = u / f, uu = -v / f, aa = 1;
    const n = Math.sqrt(rr * rr + uu * uu + aa * aa);
    const er = rr / n, eu = uu / n, ea = aa / n;
    const i3 = (py * W + px) * 3;
    pxDirCam[i3] = er; pxDirCam[i3 + 1] = eu; pxDirCam[i3 + 2] = ea;
    const dx = er * COS + ea * SIN, dz = er * SIN - ea * COS, dy = eu;
    const t = colliders.scanRay(camX, camY, camZ, dx, dy, dz, 0.3, 140);
    const i = py * W + px;
    if (t < 0) { pxCls[i] = CLS.SKY; camImage.set(px, py, [165 - Math.round(py * 0.12), 182 - Math.round(py * 0.1), 200 - Math.round(py * 0.06)]); continue; }
    pxDepth[i] = t;
    const tag = colliders._bestTag;
    let cls = CLS.GROUND, col = [58, 62, 66];
    if (tag === "ground") {
      const hx = camX + t * dx, hz = camZ + t * dz;
      let dRoad = Infinity;
      for (const s of nearRoad) { const dd = pointSegDist(hx, hz, s.ax, s.az, s.bx, s.bz); if (dd < dRoad) dRoad = dd; }
      cls = CLS.GROUND;
      const checker = Math.floor((hx + hz) / 4) % 2 === 0 ? 1 : 0.86;
      const sh = checker * (1 - Math.min(0.5, t / 170));
      col = [70 * sh + (dRoad <= 6 ? -14 : 26), 76 * sh, 74 * sh];
      if (dRoad <= 6) col = [96 * sh, 92 * sh, 60 * sh];   // 可行驶区域偏暖，便于目视区分
    } else if (tag.startsWith("bld")) { cls = CLS.BUILDING; col = [150, 156, 168]; }
    else if (tag.startsWith("tree")) { cls = CLS.TREE; col = [70, 150, 96]; }
    else if (tag.startsWith("vehicle")) { cls = CLS.VEHICLE; col = [226, 66, 66]; }
    else if (tag.startsWith("pedestrian")) { cls = CLS.PEDESTRIAN; col = [200, 110, 226]; }
    const sh = 1 - Math.min(0.45, t / 200);
    pxCls[i] = cls;
    camImage.set(px, py, [col[0] * sh, col[1] * sh, col[2] * sh]);
  }
}
writeFileSync("out/lss-camera.png", encodePNG(W, Hh, camImage.data));
console.log(`   ${W}x${Hh}，用时 ${Date.now() - t0} ms`);

// ---------- 2) LiDAR 点云，投影成图像里的稀疏深度（BEVDepth 的监督来源） ----------
console.log("2) LiDAR 点云 -> 图像稀疏深度（显式深度监督）...");
const lidar = new LidarSensor(LIDAR);
const scan = lidar.scan({ x: ego.x, z: ego.z, heading: H }, colliders);
const sparseDepth = new Float32Array(W * Hh).fill(0);   // 0 = 无数据
const sparseImg = new Canvas(W, Hh, [10, 12, 16]);
let projected = 0;
for (const p of scan.points) {
  const w = egoToWorld(p.right, p.ahead);
  const hy = CAM.mountHeight + p.up;                     // 点高（LiDAR 与相机同高同位置）
  const relX = w.x - camX, relY = hy - camY, relZ = w.z - camZ;
  // 世界 -> 相机局部
  const er = relX * COS + relZ * SIN, ea = relX * SIN - relZ * COS, eu = relY;
  if (ea <= 0.1) continue;
  const u = f * (er / ea), v = -f * (eu / ea);
  const px = Math.round(W / 2 + u), py = Math.round(Hh / 2 + v);
  if (px < 0 || py < 0 || px >= W || py >= Hh) continue;
  const dist = Math.sqrt(relX * relX + relY * relY + relZ * relZ);
  const idx = py * W + px;
  if (sparseDepth[idx] === 0 || dist < sparseDepth[idx]) {
    sparseDepth[idx] = dist;
    projected++;
    const t = Math.min(1, dist / 80);
    sparseImg.set(px, py, [60 + 195 * t, 220 - 160 * t, 255 - 200 * t]);
  }
}
console.log(`   ${scan.points.length} 点中 ${projected} 个落在画面内并投影成功`);

// ---------- 3) 逐像素深度：用稀疏 LiDAR 深度做近邻填充 ----------
const filled = new Float32Array(W * Hh).fill(0);
let filledCount = 0;
for (let py = 0; py < Hh; py++) {
  for (let px = 0; px < W; px++) {
    const i = py * W + px;
    if (sparseDepth[i] > 0) { filled[i] = sparseDepth[i]; filledCount++; continue; }
    let best = 0, bestD = Infinity;
    for (let dy = -4; dy <= 4; dy++) {
      const y = py + dy; if (y < 0 || y >= Hh) continue;
      for (let dx = -4; dx <= 4; dx++) {
        const x = px + dx; if (x < 0 || x >= W) continue;
        const d = sparseDepth[y * W + x];
        if (d > 0) { const dd = dx * dx + dy * dy; if (dd < bestD) { bestD = dd; best = d; } }
      }
    }
    if (best > 0) { filled[i] = best; filledCount++; }
  }
}
console.log(`3) 近邻填充后，${filledCount}/${W * Hh} = ${(100 * filledCount / (W * Hh)).toFixed(1)}% 的像素拿到深度（其余无法 lift）`);

// ---------- 4) 两条相机分支 + LiDAR 分支 ----------
const bevIPM = new Uint8Array(N * N);        // 无深度：假设全在地面
const bevLSS = new Uint8Array(N * N);        // LiDAR 监督深度：lift-splat
const bevOracle = new Uint8Array(N * N);     // 真值深度（上界）
function cellOf(right, ahead) {
  const ir = Math.floor((right + HALF) / BEV.cellM), ia = Math.floor((HALF - ahead) / BEV.cellM);
  if (ir < 0 || ia < 0 || ir >= N || ia >= N) return -1;
  return ia * N + ir;
}
for (let py = 0; py < Hh; py++) {
  for (let px = 0; px < W; px++) {
    const i = py * W + px;
    const cls = pxCls[i];
    // --- IPM：把像素投到地面平面（不管它其实是立着的东西）
    const u = px - W / 2, v = py - Hh / 2;
    if (v < -1) {
      const aheadOff = (-CAM.mountHeight * f) / v;
      const ahead = aheadOff + CAM.mountAhead;
      const right = (u / f) * aheadOff;
      const c = cellOf(right, ahead);
      if (c >= 0) { if (cls !== CLS.GROUND && cls !== CLS.SKY) bevIPM[c] = 1; }
    }
    if (cls === CLS.SKY) continue;
    // --- LSS：用像素自己的深度恢复 3D 位置
    for (const [depth, target] of [[filled[i], bevLSS], [pxDepth[i], bevOracle]]) {
      if (!(depth > 0)) continue;
      const er = pxDirCam[i * 3] * depth, eu = pxDirCam[i * 3 + 1] * depth, ea = pxDirCam[i * 3 + 2] * depth;
      const wx = camX + er * COS + ea * SIN, wz = camZ + er * SIN - ea * COS;
      const e = worldToEgo(wx, wz);
      const c = cellOf(e.right, e.ahead);
      if (c < 0) continue;
      if (OBSTACLE.has(cls)) target[c] = 1;
    }
  }
}
const bevLidar = new Uint8Array(N * N);
for (const p of scan.points) {
  if (p.up <= 0.3) continue;
  const c = cellOf(p.right, p.ahead);
  if (c >= 0) bevLidar[c] = 1;
}
// ---------- 5) BEV 空间融合（BEVFusion 的做法：在共享 BEV 空间合并，而非点级/决策级） ----------
const bevFused = new Uint8Array(N * N);
for (let i = 0; i < N * N; i++) bevFused[i] = (bevLSS[i] || bevLidar[i]) ? 1 : 0;

// ---------- 6) 指标 ----------
function prf(pred, gt) {
  let tp = 0, fp = 0, fn = 0;
  for (let i = 0; i < N * N; i++) {
    if (pred[i] && gt[i]) tp++; else if (pred[i]) fp++; else if (gt[i]) fn++;
  }
  const p = tp + fp ? tp / (tp + fp) : NaN, r = tp + fn ? tp / (tp + fn) : NaN;
  return { tp, fp, fn, p, r, f1: Number.isFinite(p) && Number.isFinite(r) && p + r > 0 ? (2 * p * r) / (p + r) : NaN };
}
const fmt = (v) => (Number.isFinite(v) ? v.toFixed(3) : "n/a");
console.log("\n=== 占据检测对比（真值 = 车辆 ∪ 行人 ∪ 建筑 ∪ 树）===");
console.log("  方法                                    精确率  召回率  F1      tp/fp/fn");
for (const [name, pred] of [
  ["IPM（无深度，假设全在地面）", bevIPM],
  ["LSS + LiDAR 监督深度（真实可用）", bevLSS],
  ["LSS + 真值深度（上限，非可用）", bevOracle],
  ["LiDAR 几何", bevLidar],
  ["BEV 空间融合（LSS + LiDAR）", bevFused],
]) {
  const m = prf(pred, gtOcc);
  console.log(`  ${name.padEnd(38)} ${fmt(m.p)}  ${fmt(m.r)}  ${fmt(m.f1)}   ${m.tp}/${m.fp}/${m.fn}`);
}
console.log(`\n  GT 占据格 ${count(gtOcc)} / ${N * N}`);

// ---------- 6b) 公平评法：每个分支只在自己能观测的域上，对"可见真值"评 ----------
const camSee = new Uint8Array(N * N);
for (let ia = 0; ia < N; ia++) for (let ir = 0; ir < N; ir++) {
  const right = cellRight(ir), ahead = cellAhead(ia);
  const vA = ahead - CAM.mountAhead;
  if (vA <= 0.05) continue;
  if (Math.abs((f * right) / vA) > W / 2 || Math.abs((-CAM.mountHeight * f) / vA) > Hh / 2) continue;
  camSee[ia * N + ir] = 1;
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
    // 空格的判据：射线能到达；有物体的格子：第一个命中的是它自己
    // 只用几何判可见，不碰真值。
    // 注意：物体自身所在格会被自己挡住，这里保守地判为"不可见"（需要 owner/tag 映射才能判准，
    // 见 render.mjs 的做法）；这是一个已知的保守偏差，写在报告里。
    if (colliders._best <= 0 || colliders._best > L - 0.15) lidSee[i] = 1;
  }
}
function prfOn(pred, gt, mask) {
  let tp = 0, fp = 0, fn = 0;
  for (let i = 0; i < N * N; i++) {
    if (mask && !mask[i]) continue;
    if (pred[i] && gt[i]) tp++; else if (pred[i]) fp++; else if (gt[i]) fn++;
  }
  const p = tp + fp ? tp / (tp + fp) : NaN, r = tp + fn ? tp / (tp + fn) : NaN;
  return { tp, fp, fn, p, r, f1: Number.isFinite(p) && Number.isFinite(r) && p + r > 0 ? (2 * p * r) / (p + r) : NaN };
}
const union = new Uint8Array(N * N);
for (let i = 0; i < N * N; i++) union[i] = camSee[i] || lidSee[i] ? 1 : 0;
console.log("\n=== 公平评法：各自只在自己能观测的域上评（真值 = 可见的占据格）===");
console.log("  分支                          评估域        精确率  召回率  F1");
{
  const m1 = prfOn(bevIPM, gtOcc, camSee);
  const m2 = prfOn(bevLSS, gtOcc, camSee);
  const m3 = prfOn(bevOracle, gtOcc, camSee);
  const m4 = prfOn(bevLidar, gtOcc, lidSee);
  const m5 = prfOn(bevFused, gtOcc, union);
  console.log(`  IPM（无深度）                 相机域(${count(camSee)}格)   ${fmt(m1.p)}  ${fmt(m1.r)}  ${fmt(m1.f1)}`);
  console.log(`  LSS + LiDAR 深度              相机域         ${fmt(m2.p)}  ${fmt(m2.r)}  ${fmt(m2.f1)}`);
  console.log(`  LSS + 真值深度（上限）          相机域         ${fmt(m3.p)}  ${fmt(m3.r)}  ${fmt(m3.f1)}`);
  console.log(`  LiDAR 几何                     LiDAR域(${count(lidSee)}格)  ${fmt(m4.p)}  ${fmt(m4.r)}  ${fmt(m4.f1)}`);
  console.log(`  BEV 空间融合                   并集(${count(union)}格)   ${fmt(m5.p)}  ${fmt(m5.r)}  ${fmt(m5.f1)}`);
}
// 表面指标：真值只保留"被观测到的占据"，看分支能否把看到的表面画出来
console.log("\n=== 表面指标：真值 = 可见占据（gtOcc AND 评估域）===");
{
  const vCam = new Uint8Array(N * N), vLid = new Uint8Array(N * N), vU = new Uint8Array(N * N);
  for (let i = 0; i < N * N; i++) {
    vCam[i] = gtOcc[i] && camSee[i] ? 1 : 0;
    vLid[i] = gtOcc[i] && lidSee[i] ? 1 : 0;
    vU[i] = gtOcc[i] && union[i] ? 1 : 0;
  }
  const m2 = prfOn(bevLSS, vCam, camSee);
  const m4 = prfOn(bevLidar, vLid, lidSee);
  const m5 = prfOn(bevFused, vU, union);
  console.log(`  相机可见占据格 ${count(vCam)}  LiDAR 可见占据格 ${count(vLid)}  并集 ${count(vU)}  （GT 全部占据 ${count(gtOcc)}）`);
  console.log(`  LSS + LiDAR 深度   在相机可见占据上: 精确率 ${fmt(m2.p)} 召回率 ${fmt(m2.r)} F1 ${fmt(m2.f1)}`);
  console.log(`  LiDAR 几何         在 LiDAR 可见占据上: 精确率 ${fmt(m4.p)} 召回率 ${fmt(m4.r)} F1 ${fmt(m4.f1)}`);
  console.log(`  BEV 空间融合        在并集可见占据上:  精确率 ${fmt(m5.p)} 召回率 ${fmt(m5.r)} F1 ${fmt(m5.f1)}`);
  console.log(`  => 未被任何传感器看到的占据格 ${count(gtOcc) - count(vU)} 个，必须计为 unknown 而非漏检`);
}
// ---------- 7) 渲染 ----------
const PANEL = 520, PAD = 10, TITLE = 22;
function newPanel(t, s) { const c = new Canvas(PANEL, PANEL + TITLE + 16, [16, 18, 23]); c.text(PAD, 4, t, [235, 240, 248], 2); if (s) c.text(PAD, TITLE - 8, s, [120, 130, 145], 1); return c; }
function blitScaled(dst, src, ox, oy, size) {
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const sx = Math.floor((x * src.w) / size), sy = Math.floor((y * src.h) / size);
    const i = (sy * src.w + sx) * 4;
    dst.set(ox + x, oy + y, [src.data[i], src.data[i + 1], src.data[i + 2]]);
  }
}
function bevPanel(t, s, pred, color) {
  const c = newPanel(t, s);
  const S = N;
  for (let ia = 0; ia < S; ia++) for (let ir = 0; ir < S; ir++) {
    const i = ia * S + ir;
    const col = pred[i] ? color : [22, 26, 32];
    c.rect(Math.round((ir * PANEL) / S), Math.round(TITLE + 16 + (ia * PANEL) / S), Math.max(1, Math.ceil(PANEL / S)), Math.max(1, Math.ceil(PANEL / S)), col);
  }
  // GT 轮廓
  for (let ia = 0; ia < S; ia++) for (let ir = 0; ir < S; ir++) {
    const i = ia * S + ir;
    if (!gtOcc[i]) continue;
    const edge = (ia === 0 || !gtOcc[i - S]) || (ir === 0 || !gtOcc[i - 1]) || (ia === S - 1 || !gtOcc[i + S]) || (ir === S - 1 || !gtOcc[i + 1]);
    if (edge) c.rect(Math.round((ir * PANEL) / S), Math.round(TITLE + 16 + (ia * PANEL) / S), Math.max(1, Math.ceil(PANEL / S)), Math.max(1, Math.ceil(PANEL / S)), [255, 255, 255]);
  }
  const ex = Math.round(PANEL / 2), ey = Math.round(TITLE + 16 + PANEL / 2);
  for (let i = -6; i <= 6; i++) { const w = Math.max(1, Math.round((6 - Math.abs(i)) * 0.55)); for (let j = -w; j <= w; j++) c.set(ex + j, ey - i, [255, 255, 255]); }
  return c;
}
mkdirSync("out", { recursive: true });
const pCam = newPanel("1 CAMERA IMAGE (RAYCAST)", "640 X 360 | GROUND / BUILDING / TREE / VEHICLE / PEDESTRIAN");
blitScaled(pCam, camImage, 0, TITLE + 16, PANEL);
const pSparse = newPanel("2 LIDAR DEPTH ON IMAGE", `${projected} RETURNS PROJECTED = DEPTH SUPERVISION (BEVDEPTH)`);
blitScaled(pSparse, sparseImg, 0, TITLE + 16, PANEL);
const panels = {
  cam: pCam, sparse: pSparse,
  ipm: bevPanel("3 CAMERA BEV: IPM (NO DEPTH)", "ALL PIXELS ASSUMED ON THE GROUND - SMEARS", bevIPM, [226, 66, 66]),
  lss: bevPanel("4 CAMERA BEV: LIFT-SPLAT + LIDAR DEPTH", "PER-PIXEL DEPTH, OCCUPANCY IN 3D THEN SPLAT", bevLSS, [226, 66, 66]),
  lid: bevPanel("5 LIDAR BEV (GEOMETRY)", "HEIGHT > 0.3M", bevLidar, [80, 210, 130]),
  fused: bevPanel("6 BEV-SPACE FUSION (BEVFUSION)", "SHARED BEV SPACE, NOT POINT-LEVEL", bevFused, [250, 200, 80]),
};
for (const [k, p] of Object.entries(panels)) writeFileSync(`out/lss-${k}.png`, encodePNG(p.w, p.h, p.data));
const colW = PANEL + PAD * 2, rowH = PANEL + TITLE + 16 + PAD * 2;
const comp = new Canvas(colW * 3, rowH * 2 + 30, [8, 9, 12]);
comp.text(PAD, 8, `FUSION, DONE THE LITERATURE WAY | BEVDepth (depth supervision) + BEVFusion (shared BEV space) | seed ${snap.seed} t=${snap.simTime.toFixed(1)}s`, [235, 240, 248], 1);
for (const [k, cx, cy] of [["cam", 0, 0], ["sparse", 1, 0], ["ipm", 2, 0], ["lss", 0, 1], ["lid", 1, 1], ["fused", 2, 1]])
  comp.blit(panels[k], cx * colW + PAD, 30 + cy * rowH + PAD);
writeFileSync("out/lss-composite.png", encodePNG(comp.w, comp.h, comp.data));
console.log("\n写出: out/lss-*.png 与 out/lss-composite.png");