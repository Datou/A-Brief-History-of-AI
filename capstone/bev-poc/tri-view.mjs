// tri-view.mjs — 三联图：彩色相机画面 | LiDAR 扫描画面 | 黑白灰 BEV
// 三张图用同一个 3D 视角（后上方俯视），所以能直接互相校验 BEV 是否正确。
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { Canvas, encodePNG } from "./png.mjs";
import { LidarColliderSet, LidarSensor } from "../lidar-poc/lidar.js";

const snap = JSON.parse(readFileSync("out/snapshot.json", "utf8"));
const ego = snap.ego;
const H = ego.heading, COS = Math.cos(H), SIN = Math.sin(H);
const worldToEgo = (x, z) => { const dx = x - ego.x, dz = z - ego.z; return { right: dx * COS + dz * SIN, ahead: dx * SIN - dz * COS }; };

const CAM = { width: 640, height: 360, hfovDeg: 90, mountHeight: 1.4, mountAhead: 1.2 };
const LIDAR = { channels: 32, azimuthSamples: 2048, range: 80, mountHeight: 1.75, mountAhead: 1.2, verticalFovDeg: [-30, 10] };

// ---------- 几何 ----------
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
const hex2rgb = (h) => h && h[0] === "#" ? [parseInt(h.slice(1,3),16), parseInt(h.slice(3,5),16), parseInt(h.slice(5,7),16)] : null;
const buildings = snap.objects.filter((o) => o.type === "building").map((o, i) => ({ x:o.x, z:o.z, width:o.width, depth:o.depth, height:o.height, heading:-(o.rotation||0), color: hex2rgb(o.color) || [150,156,168], gid:i }));
const trees = snap.objects.filter((o) => o.type === "tree").map((o, i) => ({ x:o.x, z:o.z, r:1.3, height:o.height||6, gid:i, color: o.kind === "pine" ? [58,110,74] : [86,146,96] }));
const actors = [...snap.traffic.map((v) => ({ ...v, kind:"vehicle", color: hex2rgb(v.color) || [230,232,226] })), ...snap.pedestrians.map((v) => ({ ...v, kind:"pedestrian", color:[190,110,210] }))];

const colliders = new LidarColliderSet();
colliders.addFootprint({ x:0, z:0, width:900, depth:900, height:0.2, base:-0.2, tag:"ground" });
for (const b of buildings) colliders.addFootprint({ x:b.x, z:b.z, width:b.width, depth:b.depth, height:b.height, heading:b.heading, tag:"bld"+b.gid });
for (const t of trees) colliders.addCylinder({ x:t.x, z:t.z, radius:0.9, height:t.height, tag:"tree"+t.gid });
for (const a of actors) colliders.addFootprint({ x:a.x, z:a.z, width:a.kind==="pedestrian"?0.6:a.width, depth:a.kind==="pedestrian"?0.6:a.depth, height:a.kind==="pedestrian"?1.7:1.5, heading:a.heading, tag:a.id });
const colorOfTag = (tag) => {
  if (!tag) return [120,124,130];
  if (tag === "ground") return [96, 100, 106];
  if (tag.startsWith("bld")) { const b = buildings[+tag.slice(3)]; return b ? b.color : [150,156,168]; }
  if (tag.startsWith("tree")) { const t = trees[+tag.slice(4)]; return t ? t.color : [86,146,96]; }
  const a = actors.find((x) => x.id === tag);
  return a ? a.color : [200, 200, 200];
};

// ---------- 1) 相机画面（彩色，和模拟器一致）----------
console.log("1) 彩色相机画面 ...");
const W = 480, Hh = 270;
const f = W / 2 / Math.tan((CAM.hfovDeg * Math.PI) / 360);
const camX = ego.x + CAM.mountAhead * SIN, camZ = ego.z - CAM.mountAhead * COS;
const camImg = new Canvas(W, Hh, [150, 165, 180]);
for (let py = 0; py < Hh; py++) {
  for (let px = 0; px < W; px++) {
    const u = px - W / 2, v = py - Hh / 2;
    const rr = u / f, uu = -v / f, aa = 1;
    const n = Math.sqrt(rr * rr + uu * uu + aa * aa);
    const er = rr / n, eu = uu / n, ea = aa / n;
    const dx = er * COS + ea * SIN, dz = er * SIN - ea * COS;
    const t = colliders.scanRay(camX, CAM.mountHeight, camZ, dx, eu, dz, 0.3, 150);
    let col;
    if (t < 0) {
      const k = py / Hh;
      col = [150 + 60 * (1 - k), 178 + 50 * (1 - k), 214 + 30 * (1 - k)];      // 天空
    } else {
      const tag = colliders._bestTag;
      const hx = camX + t * dx, hz = camZ + t * dz;
      if (tag === "ground") {
        let d = Infinity;
        for (const s of roadSegs) { const dd = pointSegDist(hx, hz, s.ax, s.az, s.bx, s.bz); if (dd < d) d = dd; }
        const sh = 1 - Math.min(0.45, t / 180);
        if (d <= 0.3) col = [242 * sh, 242 * sh, 236 * sh];                    // 白实线
        else if (d <= 6.0) col = [104 * sh, 106 * sh, 110 * sh];               // 沥青
        else col = [150 * sh, 148 * sh, 142 * sh];                             // 人行道
      } else {
        const base = colorOfTag(tag);
        const sh = 1 - Math.min(0.4, t / 220);
        col = [base[0] * sh, base[1] * sh, base[2] * sh];
      }
    }
    camImg.set(px, py, col);
  }
}
writeFileSync("out/tv-camera.png", encodePNG(W, Hh, camImg.data));

// ---------- 2) LiDAR 扫描画面 + 3) BEV（共用同一个 3D 相机）----------
console.log("2) LiDAR 点云 + 3) 黑白灰 BEV ...");
const lidar = new LidarSensor(LIDAR);
const scan = lidar.scan({ x: ego.x, z: ego.z, heading: H }, colliders);
const PANEL = 560;
const EYE = { right: 0, ahead: -15, up: 11 }, TARGET = { right: 0, ahead: 9, up: 0 };
function makeProj() {
  const fwd = { right: TARGET.right - EYE.right, ahead: TARGET.ahead - EYE.ahead, up: TARGET.up - EYE.up };
  const n = Math.hypot(fwd.right, fwd.ahead, fwd.up);
  fwd.right /= n; fwd.ahead /= n; fwd.up /= n;
  let rr = { right: fwd.ahead, ahead: -fwd.right, up: 0 };
  const rn = Math.hypot(rr.right, rr.ahead) || 1; rr = { right: rr.right/rn, ahead: rr.ahead/rn, up: 0 };
  const up = { right: rr.ahead*fwd.up, ahead: -rr.right*fwd.up, up: rr.right*fwd.ahead - rr.ahead*fwd.right };
  const fn = PANEL / 2 / Math.tan((46 * Math.PI) / 360);
  return (p) => {
    const v = { right: p.right-EYE.right, ahead: p.ahead-EYE.ahead, up: p.up-EYE.up };
    const z = v.right*fwd.right + v.ahead*fwd.ahead + v.up*fwd.up;
    if (z <= 0.4) return null;
    const x = v.right*rr.right + v.ahead*rr.ahead;
    const y = v.right*up.right + v.ahead*up.ahead + v.up*up.up;
    return [PANEL/2 + fn*x/z, PANEL/2 - fn*y/z];
  };
}
function fillPoly(c, pts, color, alpha = 1) {
  const P = pts.filter(Boolean); if (P.length < 3) return;
  let minY = Infinity, maxY = -Infinity;
  for (const p of P) { if (p[1] < minY) minY = p[1]; if (p[1] > maxY) maxY = p[1]; }
  minY = Math.max(0, Math.floor(minY)); maxY = Math.min(c.h-1, Math.ceil(maxY));
  for (let y = minY; y <= maxY; y++) {
    const xs = [];
    for (let i = 0; i < P.length; i++) {
      const a = P[i], b = P[(i+1)%P.length];
      if ((a[1] <= y && b[1] > y) || (b[1] <= y && a[1] > y)) xs.push(a[0] + ((y-a[1])*(b[0]-a[0]))/(b[1]-a[1]));
    }
    xs.sort((p,q)=>p-q);
    for (let k = 0; k+1 < xs.length; k += 2) {
      const x0 = Math.max(0, Math.round(xs[k])), x1 = Math.min(c.w-1, Math.round(xs[k+1]));
      for (let x = x0; x <= x1; x++) { if (alpha >= 1) c.set(x,y,color); else c.blend(x,y,color,alpha); }
    }
  }
}
const pr = makeProj();
const GROUND_QUAD = [[-25,-9],[25,-9],[25,25],[-25,25]].map(([r,a]) => pr({ right:r, ahead:a, up:0 }));

// --- LiDAR 原生视角：距离图像（方位角 x 俯仰角）= 雷达自己"平视"看到的画面 ---
// 变成 BEV 需要这一步之后的视角变换，不能跳过。
const AZ = 512, EL = 64;
const rangeImg = new Float32Array(AZ * EL).fill(-1);
const EL_TOP = 10 * Math.PI / 180, EL_BOT = -30 * Math.PI / 180;
for (const p of scan.points) {
  const horiz = Math.hypot(p.right, p.ahead);
  const az = Math.atan2(p.right, p.ahead);              // 0 = 正前方，顺时针为正
  const el = Math.atan2(p.up, horiz);                   // 相对雷达的俯仰
  let ai = Math.floor(((az + Math.PI) / (2 * Math.PI)) * AZ); if (ai >= AZ) ai -= AZ; if (ai < 0) ai += AZ;
  const ei = Math.floor(((EL_TOP - el) / (EL_TOP - EL_BOT)) * EL);
  if (ei < 0 || ei >= EL) continue;
  const k = ei * AZ + ai;
  if (rangeImg[k] < 0 || p.distance < rangeImg[k]) rangeImg[k] = p.distance;
}
const lidImg = new Canvas(720, 330, [255, 255, 255]);
const bx = lidImg.w / AZ, by = (lidImg.h - 40) / EL;
let empty = 0, hit = 0;
for (let ei = 0; ei < EL; ei++) for (let ai = 0; ai < AZ; ai++) {
  const d = rangeImg[ei * AZ + ai];
  let col;
  if (d < 0) { col = [246, 247, 250]; empty++; }
  else { const tt = Math.min(1, d / 55); const g = Math.round(40 + 190 * tt); col = [g, g, g]; hit++; }
  lidImg.rect(Math.round(ai * bx), 34 + Math.round(ei * by), Math.ceil(bx), Math.ceil(by), col);
}
lidImg.text(10, 4, "2 LIDAR NATIVE VIEW (RANGE IMAGE)", [30, 34, 40], 2);
lidImg.text(10, 34, `AZIMUTH 360 DEG x ELEVATION +10..-30 DEG | ${hit}/${AZ*EL} CELLS HIT | NEAR=DARK`, [140, 148, 158], 1);
lidImg.text(10, 330 - 8, "0 DEG (FRONT)", [120, 128, 140], 1);
lidImg.text(300, 330 - 8, "180 DEG (BEHIND)", [120, 128, 140], 1);
lidImg.text(600, 330 - 8, "360 DEG", [120, 128, 140], 1);
lidImg.text(10, 46, "TOP = +10 DEG (UP)", [150, 158, 168], 1);
lidImg.text(10, 330 - 22, "BOTTOM = -30 DEG", [150, 158, 168], 1);
// --- BEV：黑白灰，形状来自 LiDAR 聚类，不画颜色信息 ---
const CELL = 0.35, R = 25, NI = Math.round((R*2)/CELL);
// 只保留"立起来"的点（离地 0.3~2.4m），排除地面与高墙
// --- 点云分类（不是过滤！建筑也要识别出来）---
// 先查清传感器附近那团密集点是什么（点自带 tag）
const near2 = scan.points.filter((p) => Math.hypot(p.right, p.ahead) < 2.5);
const tagHist = {};
for (const p of near2) tagHist[p.tag] = (tagHist[p.tag] || 0) + 1;
console.log(`  传感器 2.5m 内 ${near2.length} 个回波，来源 tag:`, JSON.stringify(tagHist));
if (near2.length) {
  const ups = near2.map((p) => p.up);
  console.log(`    高度范围 ${Math.min(...ups).toFixed(2)} .. ${Math.max(...ups).toFixed(2)} m（相对雷达）`);
}
const allObstacle = scan.points.filter((p) => p.up > -1.45 && Math.hypot(p.right, p.ahead) < 34);
// 每列的"最高点"决定它是什么
const colMax = new Float32Array(NI * NI).fill(-99);
const colN = new Int16Array(NI * NI);
for (const p of allObstacle) {
  const ci = Math.floor((p.right + R) / CELL), cj = Math.floor((R - p.ahead) / CELL);
  if (ci < 0 || cj < 0 || ci >= NI || cj >= NI) continue;
  const k = cj * NI + ci;
  if (p.up > colMax[k]) colMax[k] = p.up;
  colN[k]++;
}
// 三分类：低物体（0.3~2.5m 且不再往上长）/ 高结构（>2.5m，建筑与树）/ 地面
const LOW = [], HIGH = [];
for (let cj = 0; cj < NI; cj++) for (let ci = 0; ci < NI; ci++) {
  const k = cj * NI + ci;
  if (colN[k] === 0) continue;
  const right = -R + CELL * (ci + 0.5), ahead = R - CELL * (cj + 0.5);
  if (Math.hypot(right, ahead) > 30) continue;
  if (colMax[k] > 0.75) HIGH.push({ right, ahead });        // 离地 >2.5m -> 建筑/树
  else if (colMax[k] > -1.45) LOW.push({ right, ahead });   // 0.3~2.5m -> 车/人
}
console.log(`  高结构格 ${HIGH.length}（建筑/树）  低物体格 ${LOW.length}（车/人）`);
// 对高结构做连通聚类 -> 建筑体块
function components(cells, eps) {
  const map = new Map();
  for (let i = 0; i < cells.length; i++) map.set(Math.round(cells[i].right / eps) + "," + Math.round(cells[i].ahead / eps), i);
  const seen = new Int8Array(cells.length);
  const out = [];
  for (let i = 0; i < cells.length; i++) {
    if (seen[i]) continue;
    const stack = [i]; seen[i] = 1;
    let minR = Infinity, maxR = -Infinity, minA = Infinity, maxA = -Infinity, n = 0;
    while (stack.length) {
      const j = stack.pop(); const c = cells[j]; n++;
      if (c.right < minR) minR = c.right; if (c.right > maxR) maxR = c.right;
      if (c.ahead < minA) minA = c.ahead; if (c.ahead > maxA) maxA = c.ahead;
      for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) {
        const key = Math.round((c.right + dx * eps) / eps) + "," + Math.round((c.ahead + dy * eps) / eps);
        const m = map.get(key);
        if (m !== undefined && !seen[m]) { seen[m] = 1; stack.push(m); }
      }
    }
    out.push({ right: (minR + maxR) / 2, ahead: (minA + maxA) / 2, w: maxR - minR + eps, l: maxA - minA + eps, n });
  }
  return out.filter((b) => b.n >= 4);
}
const bldClusters = components(HIGH, 0.7).filter((b) => b.w * b.l > 4).sort((p, q) => q.n - p.n).slice(0, 40);
const lowClusters = components(LOW, 0.7).filter((b) => b.n >= 5);
const vehicles = lowClusters.filter((b) => b.l >= 1.6 && b.l <= 8 && b.w >= 1.0 && b.w <= 3.2);
const peds = lowClusters.filter((b) => b.l < 1.6 && b.w < 1.6);
console.log(`  建筑体块 ${bldClusters.length}   车辆候选 ${vehicles.length}   行人候选 ${peds.length}`);
for (const v of vehicles.slice(0, 8)) console.log(`    车? right ${v.right.toFixed(1).padStart(6)} ahead ${v.ahead.toFixed(1).padStart(6)}  ${v.w.toFixed(1)}x${v.l.toFixed(1)}m`);
// 栅格（仅用于面板2的点云/面板3的底噪）
const grid = new Int8Array(NI*NI);
const gix = (r) => Math.floor((r+R)/CELL), giy = (a) => Math.floor((R-a)/CELL);
for (const c of [...LOW, ...HIGH]) { const ix = gix(c.right), iy = giy(c.ahead); if (ix>=0&&iy>=0&&ix<NI&&iy<NI) grid[iy*NI+ix] = 1; }
const bev = new Canvas(PANEL, PANEL, [255,255,255]);
fillPoly(bev, GROUND_QUAD, [234,236,240]);
// 车道线
for (const s of roadSegs) {
  const A = worldToEgo(s.ax, s.az), B = worldToEgo(s.bx, s.bz);
  const dx = B.right-A.right, da = B.ahead-A.ahead, L = Math.hypot(dx,da)||1;
  const nx = -da/L, na = dx/L, ux = dx/L, ua = da/L;
  const strip = (off, from, to, wd) => {
    const q = [[off+wd/2, from],[off+wd/2, to],[off-wd/2, to],[off-wd/2, from]].map(([o, tt]) =>
      pr({ right: A.right+ux*tt+nx*o, ahead: A.ahead+ua*tt+na*o, up: 0.02 }));
    fillPoly(bev, q, [253,253,253]);
  };
  strip(s.half-0.25, 0, L, 0.25); strip(-s.half+0.25, 0, L, 0.25);
  for (let d = 0; d < L; d += 5) strip(0, d, Math.min(d+2, L), 0.2);
}
// 物体：建筑画成高的浅灰体块，车辆画成中灰盒，行人小深灰块（黑白灰，靠形状区分）
const drawVol = (cx, cz, w, l, h, top, side) => {
  const hw = Math.max(0.35, w / 2), hl = Math.max(0.35, l / 2);
  const pt = (dr, da, du) => pr({ right: cx + dr, ahead: cz + da, up: du });
  const b = [pt(-hw,-hl,0), pt(hw,-hl,0), pt(hw,hl,0), pt(-hw,hl,0)];
  const tt = [pt(-hw,-hl,h), pt(hw,-hl,h), pt(hw,hl,h), pt(-hw,hl,h)];
  fillPoly(bev, b, [120,128,138], 0.18);
  fillPoly(bev, [b[0],b[1],tt[1],tt[0]], side);
  fillPoly(bev, [b[1],b[2],tt[2],tt[1]], side.map((v) => Math.max(0, v - 14)));
  fillPoly(bev, [b[2],b[3],tt[3],tt[2]], side);
  fillPoly(bev, [b[3],b[0],tt[0],tt[3]], side.map((v) => Math.max(0, v - 14)));
  fillPoly(bev, [tt[0],tt[1],tt[2],tt[3]], top);
};
for (const b of bldClusters) drawVol(b.right, b.ahead, b.w, b.l, 7, [246,247,249], [222,225,230]);   // 建筑：高、浅
for (const v of vehicles) drawVol(v.right, v.ahead, v.w, v.l, 1.5, [176,182,190], [140,146,155]);      // 车辆：中灰
for (const p of peds) drawVol(p.right, p.ahead, Math.max(0.5,p.w), Math.max(0.5,p.l), 1.7, [96,100,108], [70,74,80]);  // 行人：小、深bev.rect(0,0,PANEL,30,[255,255,255]);
bev.text(10, 4, "3 BEV (MONOCHROME)", [30,34,40], 2);
bev.text(10, 34, "BUILDINGS (TALL LIGHT) | VEHICLES (MID GREY) | PEDESTRIANS (SMALL DARK) | EGO BLACK", [140,148,158], 1);

mkdirSync("out", { recursive: true });
const gap = 16;
const total = PANEL*2 + W + gap*4;
const comp = new Canvas(total, PANEL + 34, [255,255,255]);
comp.text(gap, 8, "CAMERA (COLOUR)  |  LIDAR SCAN (POINTS)  |  BEV (MONOCHROME) - SAME SCENE, SAME VIEW", [30,34,40], 1);
comp.blit(camImg, gap, 34);
comp.blit(lidImg, gap*2 + W, 34);
comp.blit(bev, gap*3 + W + PANEL, 34);
writeFileSync("out/tv-lidar.png", encodePNG(lidImg.w, lidImg.h, lidImg.data));
writeFileSync("out/tv-bev.png", encodePNG(bev.w, bev.h, bev.data));
writeFileSync("out/tv-triple.png", encodePNG(comp.w, comp.h, comp.data));
console.log(`LiDAR 聚类占用格 ${grid.reduce((s,v)=>s+v,0)} | 点云 ${scan.points.length}`);
console.log("写出: out/tv-camera.png  out/tv-lidar.png  out/tv-bev.png  out/tv-triple.png");