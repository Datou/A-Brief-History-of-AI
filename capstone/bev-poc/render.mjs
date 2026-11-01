// render.mjs — 把真实仿真状态渲染成 BEV / 可观测域 / LiDAR / IPM 六张图
// 运行：node render.mjs
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { Canvas, encodePNG } from "./png.mjs";
import { LidarColliderSet, LidarSensor } from "../lidar-poc/lidar.js";

const snap = JSON.parse(readFileSync("out/snapshot.json", "utf8"));
const ego = snap.ego;
const H = ego.heading, COS = Math.cos(H), SIN = Math.sin(H);
const worldToEgo = (x, z) => { const dx = x - ego.x, dz = z - ego.z; return { right: dx * COS + dz * SIN, ahead: dx * SIN - dz * COS }; };
const egoToWorld = (right, ahead) => ({ x: ego.x + right * COS + ahead * SIN, z: ego.z + right * SIN - ahead * COS });

const BEV = { sizeM: 80, cellM: 0.25 };
const N = Math.round(BEV.sizeM / BEV.cellM);
const HALF = BEV.sizeM / 2;
const cellRight = (ir) => -HALF + BEV.cellM * (ir + 0.5);
const cellAhead = (ia) => HALF - BEV.cellM * (ia + 0.5);

const CAM = { width: 640, height: 360, hfovDeg: 90, mountHeight: 1.8, mountAhead: 1.2, pitchDeg: 0 };
const LIDAR = { channels: 32, azimuthSamples: 1024, range: 80, mountHeight: 1.8, mountAhead: 1.2 };
const LIDAR_COARSE = { channels: 16, azimuthSamples: 256, range: 80, mountHeight: 1.8, mountAhead: 1.2 };

const C = {
  bg: [12, 14, 18], panel: [18, 21, 27], grid: [38, 44, 54],
  road: [86, 92, 102], parcel: [30, 34, 42], lane: [232, 196, 60],
  route: [70, 130, 240], vehicle: [226, 66, 66], ped: [186, 96, 226], ego: [245, 248, 255],
  signalRed: [240, 60, 60], signalGreen: [70, 220, 120], signalYellow: [240, 190, 60], stopSign: [200, 90, 90],
  camB: [70, 200, 230], camC: [214, 120, 40], camA: [34, 40, 52],
  lidB: [80, 210, 130], lidC: [200, 70, 70], lidA: [34, 40, 52],
  white: [235, 240, 248], dim: [120, 130, 145], warn: [240, 170, 60],
};

function pointSegDist(px, pz, ax, az, bx, bz) {
  const vx = bx - ax, vz = bz - az;
  const wx = px - ax, wz = pz - az;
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
  roadSegs.push({ ax: a.x, az: a.z, bx: b.x, bz: b.z, half: ed.width / 2, name: ed.name });
}
const buildings = snap.objects.filter((o) => o.type === "building")
  .map((o, i) => ({ x: o.x, z: o.z, width: o.width, depth: o.depth, height: o.height, heading: -(o.rotation || 0), gid: i }));
const trees = snap.objects.filter((o) => o.type === "tree").map((o, i) => ({ x: o.x, z: o.z, r: 1.3, height: o.height, gid: i }));
const signals = snap.objects.filter((o) => o.type === "traffic_light");
const stopSigns = snap.objects.filter((o) => o.type === "stop_sign");
const actors = [
  ...snap.traffic.map((v) => ({ ...v, kind: "vehicle" })),
  ...snap.pedestrians.map((v) => ({ ...v, kind: "pedestrian" })),
  { id: "ego", kind: "vehicle", x: ego.x, z: ego.z, heading: ego.heading, width: ego.width, depth: ego.depth, speed: ego.speed, type: "car(self)" },
];
const occBoxes = buildings;

console.log("栅格化 GT BEV ...");
const ch = {};
for (const k of ["drivable", "lane", "vehicle", "pedestrian", "building", "tree"]) ch[k] = new Uint8Array(N * N);
/** 每格被哪个几何体占据。LiDAR 可见性判据要用它：格子里有物体时，第一个命中的必须是它自己 */
const owner = new Array(N * N).fill(null);

const nearRoad = roadSegs.filter((s) => pointSegDist(ego.x, ego.z, s.ax, s.az, s.bx, s.bz) < 90);
const nearBld = buildings.filter((b) => Math.sqrt((b.x - ego.x) ** 2 + (b.z - ego.z) ** 2) < 70);
const nearTree = trees.filter((t) => Math.sqrt((t.x - ego.x) ** 2 + (t.z - ego.z) ** 2) < 60);
const nearAct = actors.filter((a) => Math.sqrt((a.x - ego.x) ** 2 + (a.z - ego.z) ** 2) < 60);

for (let ia = 0; ia < N; ia++) {
  const ahead = cellAhead(ia);
  for (let ir = 0; ir < N; ir++) {
    const right = cellRight(ir);
    const w = egoToWorld(right, ahead);
    const idx = ia * N + ir;
    let dRoad = Infinity;
    for (const s of nearRoad) {
      const d = pointSegDist(w.x, w.z, s.ax, s.az, s.bx, s.bz);
      if (d < dRoad) dRoad = d;
    }
    if (dRoad <= 6.0) ch.drivable[idx] = 1;
    if (dRoad <= 0.22) ch.lane[idx] = 1;
    for (const a of nearAct) {
      const aw = a.kind === "pedestrian" ? 0.6 : a.width;
      const ad = a.kind === "pedestrian" ? 0.6 : a.depth;
      if (insideBox(w.x, w.z, a.x, a.z, aw, ad, a.heading)) {
        (a.kind === "pedestrian" ? ch.pedestrian : ch.vehicle)[idx] = 1;
        if (a.id !== "ego") owner[idx] = a.id;   // 自车不是 LiDAR 碰撞体，不能占用 owner
      }
    }
    for (const b of nearBld) {
      if (insideBox(w.x, w.z, b.x, b.z, b.width, b.depth, b.heading)) {
        if (!owner[idx]) owner[idx] = "bld" + b.gid;
        ch.building[idx] = 1;
        break;
      }
    }
    if (!owner[idx]) {
      for (const tr of nearTree) {
        if ((w.x - tr.x) ** 2 + (w.z - tr.z) ** 2 <= tr.r * tr.r) { ch.tree[idx] = 1; owner[idx] = "tree" + tr.gid; break; }
      }
    }
  }
}
const count = (a) => a.reduce((s, v) => s + v, 0);

console.log("计算相机可观测域 ...");
const f = CAM.width / 2 / Math.tan((CAM.hfovDeg * Math.PI) / 360);
const theta = (CAM.pitchDeg * Math.PI) / 180;
const camOrigin = egoToWorld(0, CAM.mountAhead);
function camInFov(right, ahead) {
  const vA = ahead - CAM.mountAhead;
  const Z = CAM.mountHeight * Math.sin(theta) + vA * Math.cos(theta);
  if (Z <= 0.05) return false;
  const Y = -CAM.mountHeight * Math.cos(theta) + vA * Math.sin(theta);
  return Math.abs((f * right) / Z) <= CAM.width / 2 && Math.abs((f * Y) / Z) <= CAM.height / 2;
}
const camB = new Uint8Array(N * N), camC = new Uint8Array(N * N), camA = new Uint8Array(N * N);
for (let ia = 0; ia < N; ia++) {
  const ahead = cellAhead(ia);
  for (let ir = 0; ir < N; ir++) {
    const right = cellRight(ir);
    const idx = ia * N + ir;
    if (!camInFov(right, ahead)) { camA[idx] = 1; continue; }
    const w = egoToWorld(right, ahead);
    const nearBlk = occBoxes.filter((b) => pointSegDist(w.x, w.z, camOrigin.x, camOrigin.z, b.x, b.z) < 40);
    if (nearBlk.length && segmentBlocked(camOrigin.x, camOrigin.z, w.x, w.z, nearBlk)) camC[idx] = 1;
    else camB[idx] = 1;
  }
}

console.log("计算 LiDAR 可观测域与点云 ...");
const colliders = new LidarColliderSet();
colliders.addFootprint({ x: 0, z: 0, width: 900, depth: 900, height: 0.2, base: -0.2, tag: "ground" });
for (const b of buildings) colliders.addFootprint({ x: b.x, z: b.z, width: b.width, depth: b.depth, height: b.height, heading: b.heading, tag: "bld" + b.gid });
for (const t of trees) colliders.addCylinder({ x: t.x, z: t.z, radius: 0.35, height: t.height || 6, tag: "tree" + t.gid });
// LiDAR 碰撞体排除自车本体：真实 LiDAR 会屏蔽自车，否则原点会出现一团自返回点云
for (const a of actors) {
  if (a.id === "ego") continue;
  colliders.addFootprint({
    x: a.x, z: a.z,
    width: a.kind === "pedestrian" ? 0.6 : a.width,
    depth: a.kind === "pedestrian" ? 0.6 : a.depth,
    height: a.kind === "pedestrian" ? 1.7 : 1.5,
    heading: a.heading, tag: a.id,
  });
}
const lidarFine = new LidarSensor(LIDAR);
const scan = lidarFine.scan({ x: ego.x, z: ego.z, heading: H }, colliders);

// LiDAR 可观测域：逐格从挂点向该格地面中心求交（用 owner/tag 判"看不见自己"的问题）
const lidSeen = new Uint8Array(N * N);
const lidRange = new Uint8Array(N * N);
{
  const mx = ego.x + LIDAR_COARSE.mountAhead * SIN;
  const mz = ego.z - LIDAR_COARSE.mountAhead * COS;
  const oy = LIDAR_COARSE.mountHeight;
  const range = LIDAR_COARSE.range;
  for (let ia = 0; ia < N; ia++) {
    const ahead = cellAhead(ia);
    for (let ir = 0; ir < N; ir++) {
      const right = cellRight(ir);
      const i = ia * N + ir;
      if (Math.sqrt(right * right + ahead * ahead) > range) continue;   // 量程外
      lidRange[i] = 1;
      const w = egoToWorld(right, ahead);
      const vx = w.x - mx, vy = -oy, vz = w.z - mz;
      const L = Math.sqrt(vx * vx + vy * vy + vz * vz);
      const t = colliders.scanRay(mx, oy, mz, vx / L, vy / L, vz / L, 0.4, range);
      const own = owner[i];
      if (own) {
        if (colliders._bestTag === own) lidSeen[i] = 1;   // 命中自己 = 看得见它的表面
      } else if (t < 0 || t > L - 0.15) {
        lidSeen[i] = 1;                                   // 空格：射线能到达
      }
    }
  }
}
const lidB = new Uint8Array(N * N), lidC = new Uint8Array(N * N), lidA = new Uint8Array(N * N);
for (let i = 0; i < N * N; i++) {
  if (!lidRange[i]) lidA[i] = 1;
  else if (lidSeen[i]) lidB[i] = 1;
  else lidC[i] = 1;
}

const actorVisibility = [];
for (const a of actors) {
  if (a.id === "ego") continue;   // 自车就在传感器上，不参与统计
  const e = worldToEgo(a.x, a.z);
  const ia = Math.floor((HALF - e.ahead) / BEV.cellM);
  const ir = Math.floor((e.right + HALF) / BEV.cellM);
  const inGrid = ia >= 0 && ir >= 0 && ia < N && ir < N;
  const idx = inGrid ? ia * N + ir : -1;
  const camState = camInFov(e.right, e.ahead) ? (inGrid && camC[idx] ? "occluded" : "visible") : "out-of-fov";
  const lidState = inGrid && lidB[idx] ? "visible" : (inGrid && lidC[idx] ? "occluded" : "out-of-range");
  actorVisibility.push({ id: a.id, kind: a.kind, ahead: e.ahead, right: e.right, dist: Math.sqrt(e.ahead ** 2 + e.right ** 2), camState, lidState });
}
const camHidden = actorVisibility.filter((v) => v.camState !== "visible").length;
const lidHidden = actorVisibility.filter((v) => v.lidState !== "visible").length;

const PANEL = 520, PAD = 10, TITLE = 22;
const MAP_RANGE = 60;
const mapScale = PANEL / (MAP_RANGE * 2);
function newPanel(title, subtitle) {
  const c = new Canvas(PANEL, PANEL + TITLE + 16, C.panel);
  c.text(PAD, 4, title, C.white, 2);
  if (subtitle) c.text(PAD, TITLE - 8, subtitle, C.dim, 1);
  return c;
}
const mapX = (right) => PANEL / 2 + right * mapScale;
const mapY = (ahead) => TITLE + 16 + PANEL / 2 - ahead * mapScale;
function drawEgoMarker(c, x, y, size = 7) {
  for (let i = -size; i <= size; i++) {
    const halfW = Math.max(1, Math.round((size - Math.abs(i)) * 0.55));
    for (let j = -halfW; j <= halfW; j++) c.set(x + j, y - i, C.ego);
  }
}

function panelWorld() {
  const c = newPanel("1 WORLD (EGO-ALIGNED)", "AHEAD UP | GRID 10M | CAMERA FOV SHOWN");
  for (let g = -MAP_RANGE; g <= MAP_RANGE; g += 10) {
    c.line(mapX(g), TITLE + 16, mapX(g), TITLE + 16 + PANEL, C.grid, 1);
    c.line(PAD, mapY(g), PANEL - PAD, mapY(g), C.grid, 1);
  }
  for (const p of snap.parcels) {
    const e = worldToEgo(p.x, p.z);
    c.rectBlend(mapX(e.right - (p.width / 2) * mapScale), mapY(e.ahead + (p.depth / 2) * mapScale), p.width * mapScale, p.depth * mapScale, p.park ? [36, 52, 40] : C.parcel, 0.9);
  }
  for (const s of roadSegs) {
    const a = worldToEgo(s.ax, s.az), b = worldToEgo(s.bx, s.bz);
    c.line(mapX(a.right), mapY(a.ahead), mapX(b.right), mapY(b.ahead), C.road, Math.max(2, Math.round(s.half * 2 * mapScale)));
  }
  for (const s of roadSegs) {
    const a = worldToEgo(s.ax, s.az), b = worldToEgo(s.bx, s.bz);
    c.line(mapX(a.right), mapY(a.ahead), mapX(b.right), mapY(b.ahead), [110, 104, 70], 1);
  }
  for (const b of buildings) {
    const e = worldToEgo(b.x, b.z);
    const cx = mapX(e.right), cy = mapY(e.ahead);
    const hw = (b.width / 2) * mapScale, hd = (b.depth / 2) * mapScale;
    const rr = Math.abs(hw * Math.cos(b.heading)) + Math.abs(hd * Math.sin(b.heading));
    const ra = Math.abs(hw * Math.sin(b.heading)) + Math.abs(hd * Math.cos(b.heading));
    const shade = 70 + Math.min(90, Math.round((b.height || 10) * 1.1));
    c.rectBlend(cx - rr, cy - ra, rr * 2, ra * 2, [shade, shade + 16, shade + 34], 1);
  }
  for (const t of trees) {
    const e = worldToEgo(t.x, t.z);
    c.dot(mapX(e.right), mapY(e.ahead), [64, 128, 84], Math.max(1, Math.round(2.6 * mapScale)));
  }
  for (let i = 1; i < snap.route.points.length; i++) {
    const a = worldToEgo(snap.route.points[i - 1].x, snap.route.points[i - 1].z);
    const b = worldToEgo(snap.route.points[i].x, snap.route.points[i].z);
    c.line(mapX(a.right), mapY(a.ahead), mapX(b.right), mapY(b.ahead), C.route, 1);
  }
  for (const side of [-1, 1]) {
    const ang = (side * (CAM.hfovDeg / 2) * Math.PI) / 180;
    const p = egoToWorld(Math.sin(ang) * 60, Math.cos(ang) * 60);
    const e = worldToEgo(p.x, p.z);
    c.line(mapX(0), mapY(CAM.mountAhead), mapX(e.right), mapY(e.ahead), [90, 170, 200], 1);
  }
  for (const v of snap.traffic) {
    const e = worldToEgo(v.x, v.z);
    c.rectBlend(mapX(e.right) - 2, mapY(e.ahead) - 3, 5, 7, C.vehicle, 1);
  }
  for (const v of snap.pedestrians) {
    const e = worldToEgo(v.x, v.z);
    c.dot(mapX(e.right), mapY(e.ahead), v.walking ? C.ped : [120, 80, 140], 3);
  }
  for (const s of signals) {
    const e = worldToEgo(s.x, s.z);
    const node = nodeById[s.nodeId];
    const col = !node ? C.signalYellow : node.signal === "red" ? C.signalRed : node.signal === "amber" ? C.signalYellow : C.signalGreen;
    c.dot(mapX(e.right), mapY(e.ahead), col, 4);
  }
  for (const s of stopSigns) {
    const e = worldToEgo(s.x, s.z);
    c.dot(mapX(e.right), mapY(e.ahead), C.stopSign, 3);
  }
  drawEgoMarker(c, mapX(0), mapY(0), 7);
  c.line(PANEL - 120, PANEL + TITLE + 4, PANEL - 20, PANEL + TITLE + 4, C.white, 1);
  c.text(PANEL - 118, PANEL + TITLE - 2, "20M", C.dim, 1);
  return c;
}

function bevPixel(c, ia, ir, color, alpha = 1) {
  const x = Math.round(ir * (PANEL / N)), y = Math.round(ia * (PANEL / N));
  const w = Math.max(1, Math.ceil(PANEL / N)), h = Math.max(1, Math.ceil(PANEL / N));
  if (alpha >= 1) c.rect(x, y, w, h, color); else c.rectBlend(x, y, w, h, color, alpha);
}
function panelBev() {
  const c = newPanel("2 GT BEV (GROUND TRUTH)", `80M X 80M @ 0.25M | ${N} X ${N} | SIMULATOR KNOWS EVERYTHING`);
  for (let ia = 0; ia < N; ia++) for (let ir = 0; ir < N; ir++) {
    const i = ia * N + ir;
    let col = C.bg;
    if (ch.drivable[i]) col = [26, 46, 42];
    if (ch.tree[i]) col = [30, 58, 40];
    if (ch.building[i]) col = [46, 54, 66];
    if (ch.lane[i]) col = C.lane;
    if (ch.vehicle[i]) col = C.vehicle;
    if (ch.pedestrian[i]) col = C.ped;
    bevPixel(c, ia, ir, col);
  }
  drawEgoMarker(c, Math.round(PANEL / 2), Math.round(PANEL / 2), 6);
  let x = PAD, y = TITLE + 20;
  const legend = [[[26, 46, 42], "DRIVABLE"], [C.lane, "LANE"], [C.vehicle, "VEHICLE"], [C.ped, "PED"], [[46, 54, 66], "BLDG"], [[30, 58, 40], "TREE"]];
  for (const [col, label] of legend) {
    c.rect(x, y, 8, 8, col);
    c.text(x + 11, y + 1, label, C.white, 1);
    x += 11 + c.textWidth(label, 1) + 8;
    if (x > PANEL - 90) { x = PAD; y += 12; }
  }
  return c;
}

function panelDomain(which) {
  const isCam = which === "cam";
  const c = newPanel(isCam ? "3 CAMERA DOMAIN (640X360 FOV90)" : "4 LIDAR DOMAIN (360 DEG, 80M)",
    isCam ? "PROJECTION + OCCLUSION BY BUILDINGS" : "PER-CELL RAYCAST OCCLUSION");
  const B = isCam ? camB : lidB, Cc = isCam ? camC : lidC, A = isCam ? camA : lidA;
  for (let ia = 0; ia < N; ia++) for (let ir = 0; ir < N; ir++) {
    const i = ia * N + ir;
    bevPixel(c, ia, ir, A[i] ? C.camA : B[i] ? (isCam ? C.camB : C.lidB) : Cc[i] ? (isCam ? C.camC : C.lidC) : C.bg);
  }
  for (const v of actorVisibility) {
    const a = actors.find((x) => x.id === v.id);
    const e = worldToEgo(a.x, a.z);
    const ir = Math.round((e.right + HALF) / BEV.cellM), ia = Math.round((HALF - e.ahead) / BEV.cellM);
    if (ir < 0 || ia < 0 || ir >= N || ia >= N) continue;
    const x = Math.round(ir * (PANEL / N)), y = Math.round(ia * (PANEL / N));
    const hidden = isCam ? v.camState !== "visible" : v.lidState !== "visible";
    const col = hidden ? C.warn : C.white;
    for (let k = -3; k <= 3; k++) { c.set(x + k, y - 3, col); c.set(x + k, y + 3, col); c.set(x - 3, y + k, col); c.set(x + 3, y + k, col); }
  }
  drawEgoMarker(c, Math.round(PANEL / 2), Math.round(PANEL / 2), 6);
  const items = isCam
    ? [[C.camB, "VISIBLE"], [C.camC, "OCCLUDED"], [C.camA, "OUT OF FOV"], [C.warn, "ACTOR NOT SEEN"]]
    : [[C.lidB, "VISIBLE"], [C.lidC, "OCCLUDED"], [C.lidA, "OUT OF RANGE"], [C.warn, "ACTOR NOT SEEN"]];
  let x = PAD, y = TITLE + 20;
  for (const [col, label] of items) {
    c.rect(x, y, 8, 8, col);
    c.text(x + 11, y + 1, label, C.white, 1);
    x += 11 + c.textWidth(label, 1) + 8;
    if (x > PANEL - 100) { x = PAD; y += 12; }
  }
  const hidden = isCam ? camHidden : lidHidden;
  c.text(PAD, PANEL + TITLE - 4, `ACTORS NOT DIRECTLY OBSERVABLE: ${hidden} / ${actorVisibility.length}`, C.warn, 1);
  return c;
}

function panelIpm() {
  const c = newPanel("5 IPM VIEW (NO LEARNING)", "GROUND-PLANE INVERSE PROJECTION = B0 BASELINE");
  const W = 320, Hh = 180;
  const fipm = W / 2 / Math.tan((CAM.hfovDeg * Math.PI) / 360);
  const scale = PANEL / W;
  for (let py = 0; py < Hh; py++) {
    for (let px = 0; px < W; px++) {
      const u = px - W / 2, v = py - Hh / 2;
      const aheadOff = (-CAM.mountHeight * fipm) / v;
      const ahead = aheadOff + CAM.mountAhead;
      const right = (u / fipm) * aheadOff;
      let col;
      if (!(v < -1) || ahead < 0 || Math.abs(right) > HALF || ahead > HALF) col = [10, 12, 15];
      else {
        const ir = Math.floor((right + HALF) / BEV.cellM), ia = Math.floor((HALF - ahead) / BEV.cellM);
        if (ir < 0 || ia < 0 || ir >= N || ia >= N) col = [10, 12, 15];
        else {
          const i = ia * N + ir;
          col = ch.vehicle[i] ? C.vehicle : ch.pedestrian[i] ? C.ped : ch.building[i] ? [46, 54, 66]
            : ch.lane[i] ? C.lane : ch.drivable[i] ? [26, 46, 42] : [14, 18, 22];
        }
      }
      c.rect(Math.round(px * scale), TITLE + 16 + Math.round(py * scale), Math.ceil(scale), Math.ceil(scale), col);
    }
  }
  c.text(PAD, PANEL + TITLE - 4, "NOTE: VERTICAL OBJECTS SMEAR - THIS IS WHY DEPTH MATTERS", C.warn, 1);
  return c;
}

function panelLidar() {
  const c = newPanel("6 LIDAR RETURNS (GEOMETRY, FREE)", `32 X 1024 = ${scan.rays} RAYS -> ${scan.points.length} POINTS, NO TRAINING`);
  const occ = new Uint8Array(N * N);
  const s = Math.max(1, Math.ceil(PANEL / N));
  for (const p of scan.points) {
    const ia = Math.floor((HALF - p.ahead) / BEV.cellM), ir = Math.floor((p.right + HALF) / BEV.cellM);
    if (ia < 0 || ir < 0 || ia >= N || ir >= N) continue;
    occ[ia * N + ir] = 1;
    const col = p.up < 0.25 ? [60, 110, 200] : p.up < 1.5 ? [70, 200, 130] : p.up < 3 ? [230, 200, 70] : [235, 90, 70];
    c.rect(Math.round(ir * (PANEL / N)), Math.round(ia * (PANEL / N)), s, s, col);
  }
  drawEgoMarker(c, Math.round(PANEL / 2), Math.round(PANEL / 2), 6);
  let x = PAD, y = TITLE + 20;
  const legend = [[[60, 110, 200], "GROUND"], [[70, 200, 130], "0.25-1.5M"], [[230, 200, 70], "1.5-3M"], [[235, 90, 70], ">3M"]];
  for (const [col, label] of legend) {
    c.rect(x, y, 8, 8, col);
    c.text(x + 11, y + 1, label, C.white, 1);
    x += 11 + c.textWidth(label, 1) + 8;
  }
  c.text(PAD, PANEL + TITLE - 4, `OCCUPIED CELLS: ${count(occ)} = ${((100 * count(occ)) / (N * N)).toFixed(1)}% OF GRID`, C.dim, 1);
  return c;
}

mkdirSync("out", { recursive: true });
const panels = { world: panelWorld(), bev: panelBev(), cam: panelDomain("cam"), lid: panelDomain("lid"), ipm: panelIpm(), lidar: panelLidar() };
for (const [k, p] of Object.entries(panels)) writeFileSync(`out/panel-${k}.png`, encodePNG(p.w, p.h, p.data));

const colW = PANEL + PAD * 2, rowH = PANEL + TITLE + 16 + PAD * 2;
const comp = new Canvas(colW * 3, rowH * 2 + 30, [8, 9, 12]);
comp.text(PAD, 8, `DRIVING ARENA | BEV + OBSERVABILITY | JevPilot seed ${snap.seed} ${snap.worldType} t=${snap.simTime.toFixed(1)}s | EGO ${(ego.speed * 3.6).toFixed(0)} KM/H`, C.white, 1);
for (const [k, cx, cy] of [["world", 0, 0], ["bev", 1, 0], ["cam", 2, 0], ["lid", 0, 1], ["ipm", 1, 1], ["lidar", 2, 1]])
  comp.blit(panels[k], cx * colW + PAD, 30 + cy * rowH + PAD);
writeFileSync("out/composite.png", encodePNG(comp.w, comp.h, comp.data));

console.log("\n=== 通道像素统计（共 " + N * N + " 格）===");
for (const k of Object.keys(ch)) console.log(`  ${k.padEnd(11)} ${String(count(ch[k])).padStart(7)} 格  ${((100 * count(ch[k])) / (N * N)).toFixed(2)}%`);
console.log("\n=== 可观测域 ===");
console.log(`  相机: 可见 ${((100 * count(camB)) / (N * N)).toFixed(1)}%  遮挡 ${((100 * count(camC)) / (N * N)).toFixed(1)}%  视场外 ${((100 * count(camA)) / (N * N)).toFixed(1)}%`);
console.log(`  LiDAR: 可见 ${((100 * count(lidB)) / (N * N)).toFixed(1)}%  遮挡 ${((100 * count(lidC)) / (N * N)).toFixed(1)}%  量程外 ${((100 * count(lidA)) / (N * N)).toFixed(1)}%`);
console.log(`  点云 ${scan.points.length} 点（${scan.rays} 射线）`);
console.log("\n=== 动态物体可观测性（z 轴：+ 前方）===");
for (const v of actorVisibility) console.log(`  ${v.id.padEnd(12)} ${v.kind.padEnd(11)} ahead ${v.ahead.toFixed(1).padStart(6)} right ${v.right.toFixed(1).padStart(6)}  cam=${v.camState.padEnd(9)} lidar=${v.lidState}`);
console.log(`  汇总: 相机直接可见 ${actorVisibility.length - camHidden}/${actorVisibility.length}   LiDAR 直接可见 ${actorVisibility.length - lidHidden}/${actorVisibility.length}`);
console.log("\n=== GT BEV ASCII 自检（每格 2.5m；D 可行驶 L 车道线 V 车 P 行人 # 建筑 T 树 . 空）===");
const S = 32, blk = N / S;
for (let ia = 0; ia < S; ia++) {
  let line = "  ";
  for (let ir = 0; ir < S; ir++) {
    const has = { d: 0, l: 0, v: 0, p: 0, b: 0, t: 0 };
    for (let y = 0; y < blk; y++) for (let x = 0; x < blk; x++) {
      const i = (ia * blk + y) * N + (ir * blk + x);
      if (ch.vehicle[i]) has.v = 1;
      if (ch.pedestrian[i]) has.p = 1;
      if (ch.building[i]) has.b = 1;
      if (ch.tree[i]) has.t = 1;
      if (ch.lane[i]) has.l = 1;
      if (ch.drivable[i]) has.d = 1;
    }
    line += has.v ? "V" : has.p ? "P" : has.b ? "#" : has.l ? "L" : has.t ? "T" : has.d ? "D" : ".";
  }
  console.log(line + (ia === 0 ? "   <- +40M AHEAD" : ia === S - 1 ? "   <- -40M BEHIND" : ""));
}
console.log("\n=== LiDAR 可观测域 ASCII（# 可见 / X 被遮挡 / . 量程外）===");
for (let ia = 0; ia < S; ia++) {
  let line = "  ";
  for (let ir = 0; ir < S; ir++) {
    const i = (ia * blk + Math.floor(blk / 2)) * N + (ir * blk + Math.floor(blk / 2));
    line += lidA[i] ? "." : lidB[i] ? "#" : "X";
  }
  console.log(line);
}
console.log("\n写出: out/panel-*.png 与 out/composite.png");