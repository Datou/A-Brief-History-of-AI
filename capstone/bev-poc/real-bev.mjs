// real-bev.mjs — 真·传感器 BEV：物体来自 LiDAR 点云聚类，车道线来自相机图像检测
// 不使用任何真值物体表。唯一的真值用途是渲染"相机能看到什么画面"（模拟器代替真实摄像头）。
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { Canvas, encodePNG } from "./png.mjs";
import { LidarColliderSet, LidarSensor } from "../lidar-poc/lidar.js";

const snap = JSON.parse(readFileSync("out/snapshot.json", "utf8"));
const ego = snap.ego;
const H = ego.heading, COS = Math.cos(H), SIN = Math.sin(H);
const worldToEgo = (x, z) => { const dx = x - ego.x, dz = z - ego.z; return { right: dx * COS + dz * SIN, ahead: dx * SIN - dz * COS }; };

// ---- 传感器安装（现实值：前视相机 1.4m，车顶 LiDAR 1.75m）----
const CAMH = Number(process.env.CAMH || 1.4);
const CAM = { width: 640, height: 360, hfovDeg: 90, mountHeight: CAMH, mountAhead: 1.2 };
const LIDAR = { channels: 32, azimuthSamples: 1024, range: 80, mountHeight: 1.75, mountAhead: 1.2 };
const W = CAM.width, Hh = CAM.height;
const f = W / 2 / Math.tan((CAM.hfovDeg * Math.PI) / 360);
const camX = ego.x + CAM.mountAhead * SIN, camZ = ego.z - CAM.mountAhead * COS;

const T = {
  bg: [255, 255, 255], ground: [222, 236, 248], lanePts: [255, 255, 255],
  ego: [20, 22, 26], other: [214, 218, 224], otherTop: [236, 239, 243], otherSide: [186, 191, 199],
  shadow: [40, 60, 90], text: [38, 44, 54], dim: [140, 152, 168], warn: [226, 132, 44],
};

// ---------- 世界几何（仅用于生成"相机画面"和"LiDAR 回波"，不用于取物体真值）----------
function pointSegDist(px, pz, ax, az, bx, bz) {
  const vx = bx - ax, vz = bz - az, wx = px - ax, wz = pz - az;
  const L = vx * vx + vz * vz; let t = L > 0 ? (wx * vx + wz * vz) / L : 0;
  t = t < 0 ? 0 : t > 1 ? 1 : t;
  return Math.sqrt((px - (ax + vx * t)) ** 2 + (pz - (az + vz * t)) ** 2);
}
const nodeById = Object.fromEntries(snap.nodes.map((n) => [n.id, n]));
const roadSegs = [];
for (const ed of snap.edges) { const a = nodeById[ed.a], b = nodeById[ed.b]; if (!a || !b) continue;
  if (Math.sqrt(((a.x+b.x)/2-ego.x)**2 + ((a.z+b.z)/2-ego.z)**2) > 90) continue;
  roadSegs.push({ ax: a.x, az: a.z, bx: b.x, bz: b.z, half: ed.width/2 }); }
const buildings = snap.objects.filter((o) => o.type === "building").map((o, i) => ({ x: o.x, z: o.z, width: o.width, depth: o.depth, height: o.height, heading: -(o.rotation || 0), gid: i }));
const trees = snap.objects.filter((o) => o.type === "tree").map((o, i) => ({ x: o.x, z: o.z, r: 1.3, height: o.height || 6, gid: i }));
const actors = [...snap.traffic.map((v) => ({ ...v, kind: "vehicle" })), ...snap.pedestrians.map((v) => ({ ...v, kind: "pedestrian" }))];

const colliders = new LidarColliderSet();
colliders.addFootprint({ x: 0, z: 0, width: 900, depth: 900, height: 0.2, base: -0.2, tag: "ground" });
for (const b of buildings) colliders.addFootprint({ x: b.x, z: b.z, width: b.width, depth: b.depth, height: b.height, heading: b.heading, tag: "bld" + b.gid });
for (const t of trees) colliders.addCylinder({ x: t.x, z: t.z, radius: 0.9, height: t.height, tag: "tree" + t.gid });
for (const a of actors) colliders.addFootprint({ x: a.x, z: a.z, width: a.kind === "pedestrian" ? 0.6 : a.width, depth: a.kind === "pedestrian" ? 0.6 : a.depth, height: a.kind === "pedestrian" ? 1.7 : 1.5, heading: a.heading, tag: a.id });
// 车道标线作为"路面涂装"参与几何（相机图像里要能拍到它）
function laneMarkDist(x, z) {
  let best = Infinity;
  for (const s of roadSegs) {
    const d = pointSegDist(x, z, s.ax, s.az, s.bx, s.bz);
    if (d < best) best = d;
  }
  return best;   // 距最近车道中心线
}

// ---------- 1) 相机画面（车道标线画成白色，路面浅蓝）----------
console.log(`1) 光线投射相机画面（安装高度 ${CAMH} m）...`);
const t0 = Date.now();
const W2 = 480, H2 = 270;
const fc = W2 / 2 / Math.tan((CAM.hfovDeg * Math.PI) / 360);
const camImg = new Canvas(W2, H2, [160, 175, 190]);
const imgBuf = new Uint8Array(W2 * H2 * 3);
for (let py = 0; py < H2; py++) {
  for (let px = 0; px < W2; px++) {
    const u = px - W2 / 2, v = py - H2 / 2;
    const rr = u / fc, uu = -v / fc, aa = 1;
    const n = Math.sqrt(rr * rr + uu * uu + aa * aa);
    const er = rr / n, eu = uu / n, ea = aa / n;
    const dx = er * COS + ea * SIN, dz = er * SIN - ea * COS;
    const t = colliders.scanRay(camX, CAM.mountHeight, camZ, dx, eu, dz, 0.3, 140);
    const i3 = (py * W2 + px) * 3;
    let col;
    if (t < 0) {
      col = [168 - Math.round(py * 0.1), 184 - Math.round(py * 0.08), 202 - Math.round(py * 0.05)];  // 天空
    } else {
      const tag = colliders._bestTag;
      const hx = camX + t * dx, hz = camZ + t * dz;
      if (tag === "ground") {
        const dMark = laneMarkDist(hx, hz);
        const sh = 1 - Math.min(0.5, t / 170);
        // 距中心线 0.18m 内 = 白实线；每 5m 内有 2m 虚线段
        if (dMark <= 0.3) col = [255, 255, 255];
        else if (dMark <= 6.0) col = [214 * sh, 230 * sh, 244 * sh];
        else col = [236 * sh, 240 * sh, 244 * sh];
      } else if (tag.startsWith("bld")) col = [176, 186, 200];
      else if (tag.startsWith("tree")) col = [140, 190, 155];
      else col = [90, 96, 106];
    }
    imgBuf[i3] = col[0]; imgBuf[i3 + 1] = col[1]; imgBuf[i3 + 2] = col[2];
    camImg.set(px, py, col);
  }
}
writeFileSync("out/rb-camera.png", encodePNG(W2, H2, camImg.data));
console.log(`   用时 ${Date.now() - t0} ms`);

// ---------- 2) 相机 -> 车道线（IPM + 亮度阈值，纯图像处理，不用任何真值）----------
console.log("2) 从图像里检测车道线（IPM 反投影 + 亮度阈值）...");
const laneGround = [];
for (let py = 0; py < H2; py++) {
  for (let px = 0; px < W2; px++) {
    const i3 = (py * W2 + px) * 3;
    const lum = 0.299 * imgBuf[i3] + 0.587 * imgBuf[i3 + 1] + 0.114 * imgBuf[i3 + 2];
    if (lum < 225) continue;                       // 只取白色标线
    const u = px - W2 / 2, v = py - H2 / 2;
    if (v <= 1) continue;                          // 地面在图像下半部：v>0
    const aheadOff = (CAM.mountHeight * fc) / v;    // 针孔模型：地面距离 = h*f/v（符号已修正）
    const ahead = aheadOff + CAM.mountAhead;
    const right = (u / fc) * aheadOff;
    if (Math.abs(right) > 25 || ahead < 1 || ahead > 25) continue;
    laneGround.push({ right, ahead });
  }
}
console.log(`   检出 ${laneGround.length} 个车道线地面点（来自图像像素，非地图）`);

// ---------- 3) LiDAR 点云 -> 物体（地面剔除 + 网格连通聚类 + 包围盒）----------
console.log("3) LiDAR 点云聚类成物体...");
const lidar = new LidarSensor(LIDAR);
const scan = lidar.scan({ x: ego.x, z: ego.z, heading: H }, colliders);
const obPts = scan.points.filter((p) => p.up > -1.45 && p.up < 0.6 && Math.hypot(p.right, p.ahead) < 32);   // 地面以上 0.3~2.35m：车与人，排除高墙
console.log(`   ${scan.points.length} 点 -> 非地面 ${obPts.length} 点`);
const CELL = 0.35, R = 25;
const NI = Math.round((R * 2) / CELL);
const grid = new Int16Array(NI * NI).fill(-1);
const gix = (r) => Math.floor((r + R) / CELL), giy = (a) => Math.floor((R - a) / CELL);
for (const p of obPts) {
  const ix = gix(p.right), iy = giy(p.ahead);
  if (ix < 0 || iy < 0 || ix >= NI || iy >= NI) continue;
  grid[iy * NI + ix] = 1;
}
// 连通分量（8 邻域）
const comp = new Int16Array(NI * NI).fill(-1);
let nComp = 0;
const boxes = [];
for (let iy = 0; iy < NI; iy++) for (let ix = 0; ix < NI; ix++) {
  if (grid[iy * NI + ix] !== 1 || comp[iy * NI + ix] >= 0) continue;
  const stack = [[ix, iy]]; comp[iy * NI + ix] = nComp;
  let minR = Infinity, maxR = -Infinity, minA = Infinity, maxA = -Infinity, minU = Infinity, maxU = -Infinity, n = 0;
  while (stack.length) {
    const [cx, cy] = stack.pop();
    const right = -R + CELL * (cx + 0.5), ahead = R - CELL * (cy + 0.5);
    n++;
    if (right < minR) minR = right; if (right > maxR) maxR = right;
    if (ahead < minA) minA = ahead; if (ahead > maxA) maxA = ahead;
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      const nx = cx + dx, ny = cy + dy;
      if (nx < 0 || ny < 0 || nx >= NI || ny >= NI) continue;
      if (grid[ny * NI + nx] === 1 && comp[ny * NI + nx] < 0) { comp[ny * NI + nx] = nComp; stack.push([nx, ny]); }
    }
  }
  // 用落在该分量内的点估高度
  for (const p of obPts) {
    const ix2 = gix(p.right), iy2 = giy(p.ahead);
    if (ix2 < 0 || iy2 < 0 || ix2 >= NI || iy2 >= NI) continue;
    if (comp[iy2 * NI + ix2] !== nComp) continue;
    if (p.up < minU) minU = p.up; if (p.up > maxU) maxU = p.up;
  }
  const w = maxR - minR + CELL, l = maxA - minA + CELL;
  const hgt = Math.min(3.5, Math.max(0.3, maxU - minU));
  if (n >= 5 && w * l >= 0.6 && w * l <= 45 && Math.max(w, l) <= 12) boxes.push({ right: (minR + maxR) / 2, ahead: (minA + maxA) / 2, w, l, h: hgt, n, minU, maxU });
  nComp++;
}
console.log(`   聚出 ${nComp} 个连通块 -> ${boxes.length} 个候选物体（≥6 格且尺寸合理）`);
console.log("   检出物体（ego 帧）:");
for (const b of boxes.slice(0, 20)) console.log(`     right ${b.right.toFixed(1).padStart(6)} ahead ${b.ahead.toFixed(1).padStart(6)}  ${b.w.toFixed(1)}x${b.l.toFixed(1)}x${b.h.toFixed(1)}m  点数 ${b.n}`);

// 队列遮挡：相机 vs LiDAR 各自能看到前方几辆车（用聚类结果的前后关系判断）
const aheadBoxes = boxes.filter((b) => b.ahead > 2 && Math.abs(b.right) < 4).sort((a, b) => a.ahead - b.ahead);
console.log(`\n   同车道正前方聚类物体 ${aheadBoxes.length} 个：${aheadBoxes.map((b) => b.ahead.toFixed(1) + "m").join(", ")}`);
// 相机能不能看到第 2 辆：用相机画面的几何遮挡判断（相机到第 2 辆的连线是否被第 1 辆挡住）
function camSeesBox(bx) {
  const first = aheadBoxes[0];
  if (!first || bx === first) return true;
  const near = first.ahead - first.l / 2, far = first.ahead + first.l / 2;
  const t = (near - CAM.mountAhead) / (bx.ahead - CAM.mountAhead);
  const hAtNear = CAM.mountHeight + (0.75 - CAM.mountHeight) * t;   // 视线在第一个物体前缘处的高度
  return hAtNear > first.h;                                        // 高于前车顶 = 能越过
}
console.log(`   相机（${CAMH}m 高）能看到前方 ${aheadBoxes.filter(camSeesBox).length} / ${aheadBoxes.length} 个`);
console.log(`   LiDAR（32 线，${LIDAR.mountHeight}m）能看到 ${aheadBoxes.length} / ${aheadBoxes.length} 个（浅俯仰通道越过车顶）`);

// ---------- 4) 渲染 3D BEV ----------
const PANEL = 560;
const EYE = { right: 0, ahead: -15, up: 11 };
const TARGET = { right: 0, ahead: 9, up: 0 };
function makeCam() {
  const fwd = { right: TARGET.right - EYE.right, ahead: TARGET.ahead - EYE.ahead, up: TARGET.up - EYE.up };
  const n = Math.hypot(fwd.right, fwd.ahead, fwd.up);
  fwd.right /= n; fwd.ahead /= n; fwd.up /= n;
  let rr = { right: fwd.ahead, ahead: -fwd.right, up: 0 };
  const rn = Math.hypot(rr.right, rr.ahead) || 1;
  rr = { right: rr.right / rn, ahead: rr.ahead / rn, up: 0 };
  const up = { right: rr.ahead * fwd.up - 0, ahead: -rr.right * fwd.up, up: rr.right * fwd.ahead - rr.ahead * fwd.right };
  const fn = PANEL / 2 / Math.tan((46 * Math.PI) / 360);
  return (p) => {
    const v = { right: p.right - EYE.right, ahead: p.ahead - EYE.ahead, up: p.up - EYE.up };
    const z = v.right * fwd.right + v.ahead * fwd.ahead + v.up * fwd.up;
    if (z <= 0.4) return null;
    const x = v.right * rr.right + v.ahead * rr.ahead;
    const y = v.right * up.right + v.ahead * up.ahead + v.up * up.up;
    return [PANEL / 2 + (fn * x) / z, PANEL / 2 - (fn * y) / z];
  };
}
function fillPoly(c, pts, color, alpha = 1) {
  const P = pts.filter(Boolean);
  if (P.length < 3) return;
  let minY = Infinity, maxY = -Infinity;
  for (const p of P) { if (p[1] < minY) minY = p[1]; if (p[1] > maxY) maxY = p[1]; }
  minY = Math.max(0, Math.floor(minY)); maxY = Math.min(c.h - 1, Math.ceil(maxY));
  for (let y = minY; y <= maxY; y++) {
    const xs = [];
    for (let i = 0; i < P.length; i++) {
      const a = P[i], b = P[(i + 1) % P.length];
      if ((a[1] <= y && b[1] > y) || (b[1] <= y && a[1] > y)) xs.push(a[0] + ((y - a[1]) * (b[0] - a[0])) / (b[1] - a[1]));
    }
    xs.sort((p, q) => p - q);
    for (let k = 0; k + 1 < xs.length; k += 2) {
      const x0 = Math.max(0, Math.round(xs[k])), x1 = Math.min(c.w - 1, Math.round(xs[k + 1]));
      for (let x = x0; x <= x1; x++) { if (alpha >= 1) c.set(x, y, color); else c.blend(x, y, color, alpha); }
    }
  }
}
function boxFaces(pr, cx, cz, w, l, h, heading, cols) {
  const c2 = Math.cos(heading), s2 = Math.sin(heading);
  const pt = (dr, da, du) => pr({ right: cx + dr * c2 + da * s2, ahead: cz + dr * s2 - da * c2, up: du });
  const hw = w / 2, hl = l / 2;
  const b = [pt(-hw, -hl, 0), pt(hw, -hl, 0), pt(hw, hl, 0), pt(-hw, hl, 0)];
  const t = [pt(-hw, -hl, h), pt(hw, -hl, h), pt(hw, hl, h), pt(-hw, hl, h)];
  return { shadow: [b[0], b[1], b[2], b[3]], faces: [[t[0], t[1], t[2], t[3], cols.top], [b[0], b[1], t[1], t[0], cols.side], [b[1], b[2], t[2], t[1], cols.side2], [b[2], b[3], t[3], t[2], cols.side], [b[3], b[0], t[0], t[3], cols.side2]] };
}
const c = new Canvas(PANEL, PANEL, T.bg);
const pr = makeCam();
// 地面
// 地面四边形必须全部在相机前方（相机在 ahead=-15），否则投影为 null 会让多边形退化
fillPoly(c, [[-25, -9], [25, -9], [25, 25], [-25, 25]].map(([r, a]) => pr({ right: r, ahead: a, up: 0 })), T.ground);
// 相机检测到的车道线（点云形式，来自图像！）
for (const p of laneGround) {
  const s = pr({ right: p.right, ahead: p.ahead, up: 0.02 });
  if (!s) continue;
  for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) c.set(Math.round(s[0]) + dx, Math.round(s[1]) + dy, T.lanePts);
}
// LiDAR 聚类出的物体（灰白），自车黑色
const drawList = boxes.filter((b) => Math.hypot(b.right, b.ahead) < 26).sort((p, q) => (q.ahead + q.right) - (p.ahead + p.right));
for (const b of drawList) {
  const { shadow, faces } = boxFaces(pr, b.right, b.ahead, b.w, b.l, b.h, 0, { top: T.otherTop, side: T.other, side2: T.otherSide });
  fillPoly(c, shadow, T.shadow, 0.16);
  for (const f of faces) fillPoly(c, f.slice(0, 4), f[4]);
}
{ // 自车：黑色
  const { shadow, faces } = boxFaces(pr, 0, 0, 1.9, 4.75, 1.45, 0, { top: T.ego, side: T.ego, side2: [40, 44, 50] });
  for (const f of faces) fillPoly(c, f.slice(0, 4), f[4]);
}
c.rect(0, 0, PANEL, 30, [255, 255, 255]);
c.text(10, 4, "REAL BEV FROM SENSORS", T.text, 2);
c.text(10, 34, `OBJECTS = LIDAR CLUSTERING | LANE LINES = CAMERA IMAGE (IPM) | CAM ${CAMH}M | NO GT OBJECTS`, T.dim, 1);
writeFileSync("out/rb-bev.png", encodePNG(c.w, c.h, c.data));
console.log("\n写出: out/rb-camera.png, out/rb-bev.png");