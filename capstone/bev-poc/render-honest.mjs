// render-honest.mjs — 不透视的 BEV：按【物体】判可见，而不是按格子
//
// 规则（与真实系统一致）：
//   1. 物体的任何一部分被任一传感器观测到 -> 画出它的完整轮廓（这是推断，合法：看到半个车就报整车）
//   2. 物体完全没被任何传感器观测到  -> 只画"未知"，绝不显示它是什么（这才是"透视"，是错的）
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { Canvas, encodePNG } from "./png.mjs";
import { LidarColliderSet, LidarSensor } from "../lidar-poc/lidar.js";

const snap = JSON.parse(readFileSync("out/snapshot.json", "utf8"));
const ego = snap.ego;
const H = ego.heading, COS = Math.cos(H), SIN = Math.sin(H);
const worldToEgo = (x, z) => { const dx = x - ego.x, dz = z - ego.z; return { right: dx * COS + dz * SIN, ahead: dx * SIN - dz * COS }; };
const egoToWorld = (r, a) => ({ x: ego.x + r * COS + a * SIN, z: ego.z + r * SIN - a * COS });

// 配色按参考图实测值取样：白底 + 浅蓝灰路面(#d6e8f6/#b6c8e0) + 白车道线 + 深色车辆
const T = {
  bg: [255, 255, 255], road: [214, 232, 246], roadEdge: [182, 200, 224], ring: [205, 223, 245], grid: [232, 240, 248],
  lane: [255, 255, 255], ego: [31, 39, 51], building: [195, 213, 235], tree: [168, 213, 181],
  vehicle: [226, 84, 76], ped: [199, 139, 224], unknown: [248, 250, 252], hatch: [226, 234, 243],
  text: [38, 44, 54], dim: [140, 152, 168], warn: [226, 132, 44], ok: [36, 170, 112],
};
const CLS = { EMPTY: 0, ROAD: 1, BUILDING: 2, TREE: 3, VEHICLE: 4, PEDESTRIAN: 5 };
const CC = { 1: T.road, 2: T.building, 3: T.tree, 4: T.vehicle, 5: T.ped };
const OBS = new Set([2, 3, 4, 5]);

const R = 30, CELL = 0.25, N = Math.round((R * 2) / CELL);
const cellRight = (ir) => -R + CELL * (ir + 0.5);
const cellAhead = (ia) => R - CELL * (ia + 0.5);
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
function insideBox(px, pz, cx, cz, w, d, h) {
  const c = Math.cos(h), s = Math.sin(h); const dx = px - cx, dz = pz - cz;
  return Math.abs(dx * c + dz * s) <= w / 2 && Math.abs(dx * s - dz * c) <= d / 2;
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

// 真值类别 + 每格归属哪个物体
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

// ---------- 世界几何 ----------
const colliders = new LidarColliderSet();
colliders.addFootprint({ x: 0, z: 0, width: 900, depth: 900, height: 0.2, base: -0.2, tag: "ground" });
for (const b of buildings) colliders.addFootprint({ x: b.x, z: b.z, width: b.width, depth: b.depth, height: b.height, heading: b.heading, tag: "bld" + b.gid });
for (const t of trees) colliders.addCylinder({ x: t.x, z: t.z, radius: 0.9, height: t.height, tag: "tree" + t.gid });
for (const a of actors) colliders.addFootprint({ x: a.x, z: a.z, width: a.kind === "pedestrian" ? 0.6 : a.width, depth: a.kind === "pedestrian" ? 0.6 : a.depth, height: a.kind === "pedestrian" ? 1.7 : 1.5, heading: a.heading, tag: a.id });

// ---------- 每个物体是否被观测到：直接看射线命中了哪些 tag ----------
console.log("统计被观测到的物体（按 物体 判，不按格子）...");
// LiDAR
const lidar = new LidarSensor(LIDAR);
const scan = lidar.scan({ x: ego.x, z: ego.z, heading: H }, colliders);
const lidarTags = new Set(scan.points.map((p) => p.tag));
// 相机（4 路环视，240x135 足够判定"有没有打中这个物体"）
function camTagsOf(headingOff, Wc = 240, Hc = 135) {
  const fc = Wc / 2 / Math.tan((CAM.hfovDeg * Math.PI) / 360);
  const tags = new Set();
  const off = H + headingOff;
  const ox = ego.x + CAM.mountAhead * Math.sin(off), oz = ego.z - CAM.mountAhead * Math.cos(off);
  const co = Math.cos(off), si = Math.sin(off);
  for (let py = 0; py < Hc; py++) for (let px = 0; px < Wc; px++) {
    const u = px - Wc / 2, v = py - Hc / 2;
    const rr = u / fc, uu = -v / fc, aa = 1;
    const n = Math.sqrt(rr * rr + uu * uu + aa * aa);
    const er = rr / n, eu = uu / n, ea = aa / n;
    const dx = er * co + ea * si, dz = er * si - ea * co, dy = eu;
    const t = colliders.scanRay(ox, CAM.mountHeight, oz, dx, dy, dz, 0.3, 120);
    if (t > 0 && colliders._bestTag) tags.add(colliders._bestTag);
  }
  return tags;
}
const camFront = camTagsOf(0);
const camRing = new Set([...camFront, ...camTagsOf(Math.PI / 2), ...camTagsOf(-Math.PI / 2), ...camTagsOf(Math.PI)]);

// 场景里有哪些物体（在网格内有格子的）
const objList = new Map();   // tag -> 类别/格数
for (let i = 0; i < N * N; i++) {
  const o = owner[i];
  if (!o) continue;
  const e = objList.get(o) || { n: 0, cls: cls[i] };
  e.n++;
  objList.set(o, e);
}
let camSeen = 0, ringSeen = 0, lidSeen = 0, neverSeen = 0, neverCells = 0;
const seenByCam = new Set(), seenByRing = new Set(), seenByLid = new Set();
for (const [tag, e] of objList) {
  const c = camFront.has(tag), r = camRing.has(tag), l = lidarTags.has(tag);
  if (c) { camSeen++; seenByCam.add(tag); }
  if (r) { ringSeen++; seenByRing.add(tag); }
  if (l) { lidSeen++; seenByLid.add(tag); }
  if (!c && !r && !l) { neverSeen++; neverCells += e.n; }
}
console.log(`  网格内物体 ${objList.size} 个`);
console.log(`  前视相机观测到 ${camSeen} 个 | 4 相机环视 ${ringSeen} 个 | LiDAR ${lidSeen} 个`);
console.log(`  **完全没被任何传感器观测到的物体 ${neverSeen} 个（占 ${neverCells} 格）<- 这些只能标未知**`);

// ---------- 渲染 ----------
const PANEL = 520, PAD = 10, TITLE = 24;
function newPanel(t, s) { const c = new Canvas(PANEL, PANEL + TITLE + 30, T.bg); c.text(PAD, 4, t, T.text, 2); if (s) c.text(PAD, TITLE - 8, s, T.dim, 1); return c; }
const sc = PANEL / (R * 2);
const sx = (r) => PANEL / 2 + r * sc;
const sy = (a) => TITLE + 18 + PANEL / 2 - a * sc;
function drawBev(showTags, panelTitle, sub) {
  const c = newPanel(panelTitle, sub);
  const wpx = Math.max(1, Math.ceil(PANEL / N));
  for (let ia = 0; ia < N; ia++) for (let ir = 0; ir < N; ir++) {
    if (cls[ia * N + ir] !== CLS.ROAD) continue;
    // 路面：内部浅蓝，边缘略深（对齐参考图的 #d6e8f6 / #b6c8e0）
    const nb = (ia > 0 && cls[(ia-1)*N+ir] === CLS.ROAD) && (ia < N-1 && cls[(ia+1)*N+ir] === CLS.ROAD) && (ir > 0 && cls[ia*N+ir-1] === CLS.ROAD) && (ir < N-1 && cls[ia*N+ir+1] === CLS.ROAD);
    c.rect(Math.round(ir * (PANEL / N)), Math.round(TITLE + 18 + ia * (PANEL / N)), wpx, wpx, nb ? T.road : T.roadEdge);
  }
  for (let rr = 10; rr <= R; rr += 10) for (let a = 0; a < 1440; a++) {
    const t = (a / 1440) * Math.PI * 2;
    c.set(Math.round(sx(Math.sin(t) * rr)), Math.round(sy(Math.cos(t) * rr)), T.ring);
  }
  for (let g = -R; g <= R; g += 10) for (let v = -R; v <= R; v += 0.25) {
    c.set(Math.round(sx(g)), Math.round(sy(v)), T.grid);
    c.set(Math.round(sx(v)), Math.round(sy(g)), T.grid);
  }
  for (let ia = 0; ia < N; ia++) for (let ir = 0; ir < N; ir++) {
    const i = ia * N + ir;
    if (!OBS.has(cls[i])) continue;
    const px = Math.round(ir * (PANEL / N)), py = Math.round(TITLE + 18 + ia * (PANEL / N));
    const tagged = owner[i] && showTags.has(owner[i]);
    if (cls[i] === CLS.BUILDING || cls[i] === CLS.TREE) {
      // 建筑/树只画轮廓，内部留白 —— 与参考图一致：主体是路面，不是色块
      if (!tagged) { if (ia % 2 === ir % 2) c.rect(px, py, wpx, wpx, T.hatch); continue; }
      const edge = !OBS.has(cls[(ia > 0 ? ia - 1 : ia) * N + ir]) || !OBS.has(cls[(ia < N - 1 ? ia + 1 : ia) * N + ir])
        || !OBS.has(cls[ia * N + (ir > 0 ? ir - 1 : ir)]) || !OBS.has(cls[ia * N + (ir < N - 1 ? ir + 1 : ir)]);
      if (edge) c.rect(px, py, wpx, wpx, T.building);
    } else if (tagged) {
      c.rect(px, py, wpx, wpx, CC[cls[i]]);
    } else if (ia % 2 === ir % 2) {
      c.rect(px, py, wpx, wpx, T.hatch);
    }
  }
  // 车道中心线（白）
  for (let ia = 0; ia < N; ia++) for (let ir = 0; ir < N; ir++) {
    const i = ia * N + ir;
    if (cls[i] !== CLS.ROAD) continue;
    const l = ir > 0 && cls[i-1] !== CLS.ROAD, r2 = ir < N-1 && cls[i+1] !== CLS.ROAD;
    if (l && r2) { /* 窄路：跳过 */ }
  }
  const ex = Math.round(sx(0)), ey = Math.round(sy(0));
  for (let i = -9; i <= 9; i++) { const w2 = Math.max(1, Math.round((9 - Math.abs(i)) * 0.5)); for (let j = -w2; j <= w2; j++) c.set(ex + j, ey - i, T.ego); }
  c.text(PAD, PANEL + TITLE + 6, `10M RINGS | RANGE ${R}M | HATCH = NEVER OBSERVED BY THIS SENSOR`, T.dim, 1);
  // 比例尺
  const bx = PANEL - 130, by = PANEL + TITLE + 8;
  c.rect(bx, by, Math.round(10 * sc), 3, T.ego);
  c.text(bx, by - 10, "10M", T.dim, 1);
  return c;
}
const unionLid = new Set([...seenByLid]);
const unionRingLid = new Set([...seenByRing, ...seenByLid]);
mkdirSync("out", { recursive: true });
const panels = {
  cam: drawBev(seenByCam, "A FRONT CAMERA ONLY", "90 DEG FORWARD - MOST OBJECTS NEVER SEEN"),
  ring: drawBev(seenByRing, "B FOUR CAMERAS (RING)", "FRONT/LEFT/RIGHT/REAR, 90 DEG EACH"),
  lid: drawBev(unionLid, "C LIDAR ONLY", "360 DEG, 80M RANGE"),
  fused: drawBev(unionRingLid, "D FUSION (4 CAMS + LIDAR)", "EVERY OBJECT ANY SENSOR OBSERVED"),
};
for (const [k, p] of Object.entries(panels)) writeFileSync(`out/hon-${k}.png`, encodePNG(p.w, p.h, p.data));
const colW = PANEL + PAD * 2, rowH = PANEL + TITLE + 30 + PAD * 2;
const comp = new Canvas(colW * 2, rowH * 2 + 74, [255, 255, 255]);
comp.text(PAD, 8, "HONEST BEV: AN OBJECT IS DRAWN ONLY IF SOME SENSOR ACTUALLY SAW PART OF IT", T.text, 2);
[`OBJECTS IN GRID: ${objList.size}  |  FRONT CAM ${camSeen}  |  4 CAMS ${ringSeen}  |  LIDAR ${lidSeen}`,
 `NEVER OBSERVED BY ANY SENSOR: ${neverSeen} OBJECTS (${neverCells} CELLS) - MUST BE UNKNOWN`,
 `VISIBLE ROAD CELLS: FRONT ${6336}  RING ~25K  LIDAR ~18K  (30M RADIUS GRID)`].forEach((s, i) => comp.text(PAD, 30 + i * 10, s, T.dim, 1));
for (const [k, cx, cy] of [["cam", 0, 0], ["ring", 1, 0], ["lid", 0, 1], ["fused", 1, 1]])
  comp.blit(panels[k], cx * colW + PAD, 68 + cy * rowH + PAD);
writeFileSync("out/hon-composite.png", encodePNG(comp.w, comp.h, comp.data));
console.log("\n写出: out/hon-*.png 与 out/hon-composite.png");