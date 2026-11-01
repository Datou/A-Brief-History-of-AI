// render-3d.mjs — 真·三维 BEV 视角渲染（不是平面俯视图）
// 相机在自车后方偏上俯视，地面是个大四边形，在透视下自然形成"浅蓝梯形 + 收敛网格"，
// 物体是有体积的盒子并带地面阴影 —— 这才是 FSD / ADS 那种 BEV 显示的样子。
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { Canvas, encodePNG } from "./png.mjs";
import { LidarColliderSet, LidarSensor } from "../lidar-poc/lidar.js";

const snap = JSON.parse(readFileSync("out/snapshot.json", "utf8"));
const ego = snap.ego;
const H = ego.heading, COS = Math.cos(H), SIN = Math.sin(H);
const worldToEgo = (x, z) => { const dx = x - ego.x, dz = z - ego.z; return { right: dx * COS + dz * SIN, ahead: dx * SIN - dz * COS }; };
const egoToWorld = (r, a) => ({ x: ego.x + r * COS + a * SIN, z: ego.z + r * SIN - a * COS });

// ---- 参考图实测配色 ----
const T = {
  bg: [255, 255, 255], ground: [214, 232, 246], groundFar: [232, 240, 248],
  road: [200, 222, 242], lane: [255, 255, 255], grid: [188, 208, 232],
  bldTop: [238, 244, 251], bldSide: [195, 213, 235], bldSide2: [176, 196, 222],
  treeTop: [168, 213, 181], treeSide: [126, 178, 142],
  vehTop: [240, 110, 100], vehSide: [226, 84, 76], vehSide2: [198, 66, 60],
  pedTop: [212, 158, 232], pedSide: [186, 122, 214],
  egoTop: [240, 244, 248], egoSide: [52, 62, 76],
  shadow: [40, 60, 90], ring: [255, 255, 255], text: [38, 44, 54], dim: [140, 152, 168],
};

// ---- 三维相机：位于自车后方偏上，俯视 ----
const RANGE = 30;
const EYE = { right: 0, ahead: -15, up: 11 };
const TARGET = { right: 0, ahead: 9, up: 0 };
function makeCam(PANEL, fovDeg) {
  const fwd = { right: TARGET.right - EYE.right, ahead: TARGET.ahead - EYE.ahead, up: TARGET.up - EYE.up };
  const n = Math.hypot(fwd.right, fwd.ahead, fwd.up);
  fwd.right /= n; fwd.ahead /= n; fwd.up /= n;
  // right = fwd x up(0,0,1)
  let rr = { right: fwd.ahead * 1 - fwd.up * 0, ahead: fwd.up * 0 - fwd.right * 1, up: 0 };
  const rn = Math.hypot(rr.right, rr.ahead, rr.up) || 1;
  rr = { right: rr.right / rn, ahead: rr.ahead / rn, up: 0 };
  const up = {
    right: rr.ahead * fwd.up - rr.up * fwd.ahead,
    ahead: rr.up * fwd.right - rr.right * fwd.up,
    up: rr.right * fwd.ahead - rr.ahead * fwd.right,
  };
  const f = PANEL / 2 / Math.tan((fovDeg * Math.PI) / 360);
  return {
    f,
    project(p) {
      const v = { right: p.right - EYE.right, ahead: p.ahead - EYE.ahead, up: p.up - EYE.up };
      const z = v.right * fwd.right + v.ahead * fwd.ahead + v.up * fwd.up;
      if (z <= 0.4) return null;
      const x = v.right * rr.right + v.ahead * rr.ahead + v.up * rr.up;
      const y = v.right * up.right + v.ahead * up.ahead + v.up * up.up;
      return [PANEL / 2 + (f * x) / z, PANEL / 2 - (f * y) / z, z];
    },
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
// 三维盒子 -> 可见面
function boxFaces(cx, cz, w, l, h, heading, up0 = 0) {
  const c = Math.cos(heading), s = Math.sin(heading);
  const corner = (dr, da, du) => ({ right: cx + dr * c + da * s, ahead: cx * 0 + cz + dr * s - da * c, up: up0 + du });
  const hw = w / 2, hl = l / 2;
  const b = [corner(-hw, -hl, 0), corner(hw, -hl, 0), corner(hw, hl, 0), corner(-hw, hl, 0)];
  const t = [corner(-hw, -hl, h), corner(hw, -hl, 0 + h), corner(hw, hl, h), corner(-hw, hl, h)];
  const faces = [];
  faces.push({ key: "top", pts: t, dist: (cx + cz) / 2, color: null });
  const sides = [[0, 1], [1, 2], [2, 3], [3, 0]];
  for (const [i, j] of sides) faces.push({ key: "side" + i, pts: [b[i], b[j], t[j], t[i]], dist: (cx + cz) / 2 });
  return faces;
}

// ---- 场景数据 ----
const nodeById = Object.fromEntries(snap.nodes.map((n) => [n.id, n]));
const roadSegs = [];
for (const ed of snap.edges) { const a = nodeById[ed.a], b = nodeById[ed.b]; if (!a || !b) continue;
  if (Math.sqrt(((a.x+b.x)/2-ego.x)**2 + ((a.z+b.z)/2-ego.z)**2) > 70) continue;
  roadSegs.push({ a, b, half: ed.width / 2 }); }
const buildings = snap.objects.filter((o) => o.type === "building").map((o, i) => ({ x: o.x, z: o.z, width: o.width, depth: o.depth, height: o.height, heading: -(o.rotation || 0), gid: i, tag: "bld" + i }));
const trees = snap.objects.filter((o) => o.type === "tree").map((o, i) => ({ x: o.x, z: o.z, r: 1.3, height: o.height || 6, gid: i, tag: "tree" + i }));
const actors = [...snap.traffic.map((v) => ({ ...v, kind: "vehicle" })), ...snap.pedestrians.map((v) => ({ ...v, kind: "pedestrian" }))];

// ---- 哪些物体被观测到（决定画不画） ----
const colliders = new LidarColliderSet();
colliders.addFootprint({ x: 0, z: 0, width: 900, depth: 900, height: 0.2, base: -0.2, tag: "ground" });
for (const b of buildings) colliders.addFootprint({ x: b.x, z: b.z, width: b.width, depth: b.depth, height: b.height, heading: b.heading, tag: b.tag });
for (const t of trees) colliders.addCylinder({ x: t.x, z: t.z, radius: 0.9, height: t.height, tag: t.tag });
for (const a of actors) colliders.addFootprint({ x: a.x, z: a.z, width: a.kind === "pedestrian" ? 0.6 : a.width, depth: a.kind === "pedestrian" ? 0.6 : a.depth, height: a.kind === "pedestrian" ? 1.7 : 1.5, heading: a.heading, tag: a.id });
const lidar = new LidarSensor({ channels: 32, azimuthSamples: 1024, range: 80, mountHeight: 1.8, mountAhead: 1.2 });
const lidTags = new Set(lidar.scan({ x: ego.x, z: ego.z, heading: H }, colliders).points.map((p) => p.tag));
const CAM = { width: 640, height: 360, hfovDeg: 90, mountHeight: 1.8, mountAhead: 1.2 };
const fcam = CAM.width / 2 / Math.tan((CAM.hfovDeg * Math.PI) / 360);
function camTags() {
  const tags = new Set();
  const ox = ego.x + CAM.mountAhead * SIN, oz = ego.z - CAM.mountAhead * COS;
  for (let py = 0; py < 135; py++) for (let px = 0; px < 240; px++) {
    const u = px - 120, v = py - 67.5;
    const rr = u / (fcam / 2.6667), uu = -v / (fcam / 2.6667), aa = 1;
    const n = Math.sqrt(rr * rr + uu * uu + aa * aa);
    const er = rr / n, eu = uu / n, ea = aa / n;
    const dx = er * COS + ea * SIN, dz = er * SIN - ea * COS;
    const t = colliders.scanRay(ox, CAM.mountHeight, oz, dx, eu, dz, 0.3, 120);
    if (t > 0 && colliders._bestTag) tags.add(colliders._bestTag);
  }
  return tags;
}
const camFrontTags = camTags();
console.log(`LiDAR 观测物体 ${lidTags.size} 个；前视相机观测 ${camFrontTags.size} 个`);

// ---- 渲染 ----
const PANEL = 560;
function render(showTags, title, sub) {
  const c = new Canvas(PANEL, PANEL, T.bg);
  const cam = makeCam(PANEL, 46);
  const pr = (p) => cam.project(p);
  const egoPt = (x, z, up = 0) => { const e = worldToEgo(x, z); return { right: e.right, ahead: e.ahead, up }; };

  // 1) 地面（大四边形 -> 透视下就是浅蓝梯形）
  const g = [[-RANGE, -RANGE], [RANGE, -RANGE], [RANGE, RANGE], [-RANGE, RANGE]].map(([r, a]) => pr({ right: r, ahead: a, up: 0 }));
  fillPoly(c, g, T.ground);
  // 3) 路面 + 车道中心线
  for (const s of roadSegs) {
    const A = worldToEgo(s.a.x, s.a.z), B = worldToEgo(s.b.x, s.b.z);
    const dx = B.right - A.right, da = B.ahead - A.ahead, L = Math.hypot(dx, da) || 1;
    const nx = -da / L, na = dx / L;
    const quad = [
      pr({ right: A.right + nx * s.half, ahead: A.ahead + na * s.half, up: 0.02 }),
      pr({ right: B.right + nx * s.half, ahead: B.ahead + na * s.half, up: 0.02 }),
      pr({ right: B.right - nx * s.half, ahead: B.ahead - na * s.half, up: 0.02 }),
      pr({ right: A.right - nx * s.half, ahead: A.ahead - na * s.half, up: 0.02 }),
    ];
    fillPoly(c, quad, T.road);
    // 车道线（来源 = 地图/导航数据，用户指定的合法来源；不是视觉感知）
    const ux = dx / L, ua = da / L;   // 复用上面已声明的 dx/da/L
    const strip = (off, from, to, width) => {
      const p0 = { right: A.right + ux * from + nx * (off + width / 2), ahead: A.ahead + ua * from + na * (off + width / 2), up: 0.03 };
      const p1 = { right: A.right + ux * to + nx * (off + width / 2), ahead: A.ahead + ua * to + na * (off + width / 2), up: 0.03 };
      const p2 = { right: A.right + ux * to + nx * (off - width / 2), ahead: A.ahead + ua * to + na * (off - width / 2), up: 0.03 };
      const p3 = { right: A.right + ux * from + nx * (off - width / 2), ahead: A.ahead + ua * from + na * (off - width / 2), up: 0.03 };
      fillPoly(c, [pr(p0), pr(p1), pr(p2), pr(p3)], T.lane);
    };
    // 路缘：两侧实线
    strip(s.half - 0.2, 0, L, 0.25);
    strip(-s.half + 0.2, 0, L, 0.25);
    // 中心线：虚线（2m 线 / 3m 空），双车道道路的分隔线
    for (let d = 0; d < L; d += 5) strip(0, d, Math.min(d + 2, L), 0.18);
  }
  // 4) 距离环（白色，10/20/30m）
  for (let r = 10; r <= 30; r += 10) {
    for (let a = 0; a < 720; a++) {
      const t0 = (a / 720) * Math.PI * 2, t1 = ((a + 1) / 720) * Math.PI * 2;
      const A = pr({ right: Math.sin(t0) * r, ahead: Math.cos(t0) * r, up: 0.04 });
      const B = pr({ right: Math.sin(t1) * r, ahead: Math.cos(t1) * r, up: 0.04 });
      if (A && B) { const n = Math.ceil(Math.hypot(B[0]-A[0], B[1]-A[1])); for (let i = 0; i <= n; i++) { const t = i/n; c.set(Math.round(A[0]+(B[0]-A[0])*t), Math.round(A[1]+(B[1]-A[1])*t), T.ring); } }
    }
  }
  // 5) 物体（只画被观测到的；远的先画）
  const items = [];
  for (const b of buildings) {
    const e = worldToEgo(b.x, b.z);
    if (Math.hypot(e.right, e.ahead) > RANGE + 14) continue;
    items.push({ kind: "bld", e, obj: b, seen: showTags.has(b.tag), h: Math.min(b.height, 26) });
  }
  for (const t of trees) { const e = worldToEgo(t.x, t.z); if (Math.hypot(e.right, e.ahead) > RANGE + 8) continue; items.push({ kind: "tree", e, obj: t, seen: showTags.has(t.tag), h: t.height }); }
  for (const a of actors) { const e = worldToEgo(a.x, a.z); if (Math.hypot(e.right, e.ahead) > RANGE + 4) continue; items.push({ kind: a.kind, e, obj: a, seen: showTags.has(a.id), h: a.kind === "pedestrian" ? 1.7 : 1.5 }); }
  items.sort((p, q) => (q.e.ahead + q.e.right) - (p.e.ahead + p.e.right));
  const drawBox = (cx, cz, w, l, h, heading, cols) => {
    const c2 = Math.cos(heading), s2 = Math.sin(heading);
    const pt = (dr, da, du) => pr({ right: cx + dr * c2 + da * s2, ahead: cz + dr * s2 - da * c2, up: du });
    const hw = w / 2, hl = l / 2;
    const b = [pt(-hw, -hl, 0), pt(hw, -hl, 0), pt(hw, hl, 0), pt(-hw, hl, 0)];
    const t = [pt(-hw, -hl, h), pt(hw, -hl, h), pt(hw, hl, h), pt(-hw, hl, h)];
    // 地面阴影
    fillPoly(c, [b[0], b[1], b[2], b[3]], T.shadow, 0.16);
    const faces = [[t[0], t[1], t[2], t[3], cols.top]];
    for (let i = 0; i < 4; i++) {
      const j = (i + 1) % 4;
      faces.push([b[i], b[j], t[j], t[i], i % 2 === 0 ? cols.side : cols.side2]);
    }
    for (const f of faces) {
      const pts = f.slice(0, 4);
      const col = f[4];
      if (pts.some((p) => !p)) continue;
      fillPoly(c, pts, col);
    }
  };
  for (const it of items) {
    if (!it.seen) continue;                      // 从未观测到 -> 不画（不透视）
    if (it.kind === "bld") drawBox(it.e.right, it.e.ahead, it.obj.width, it.obj.depth, it.h, it.obj.heading, { top: T.bldTop, side: T.bldSide, side2: T.bldSide2 });
    else if (it.kind === "tree") drawBox(it.e.right, it.e.ahead, 2.4, 2.4, it.h, 0, { top: T.treeTop, side: T.treeSide, side2: T.treeSide });
    else if (it.kind === "vehicle") drawBox(it.e.right, it.e.ahead, it.obj.width, it.obj.depth, 1.5, it.obj.heading, { top: T.vehTop, side: T.vehSide, side2: T.vehSide2 });
    else drawBox(it.e.right, it.e.ahead, 0.6, 0.6, 1.7, 0, { top: T.pedTop, side: T.pedSide, side2: T.pedSide });
  }
  // 6) 自车（最上层）
  drawBox(0, 0, 1.9, 4.75, 1.45, 0, { top: T.egoTop, side: T.egoSide, side2: T.egoSide });
  // 标题
  c.rect(0, 0, PANEL, 26, [255, 255, 255]);
  c.text(10, 4, title, T.text, 2);
  c.text(10, 30, sub, T.dim, 1);
  return c;
}

mkdirSync("out", { recursive: true });
const a = render(lidTags, "3D BEV - GT DERIVED", "ORACLE VIEW: GROUND-TRUTH OBJECTS, GATED BY SENSOR VISIBILITY. NOT COMPUTED FROM SENSOR DATA.");
const b2 = render(camFrontTags, "3D BEV - FRONT CAMERA GATE", "SAME ORACLE GEOMETRY, GATED BY WHAT THE FRONT CAMERA COULD HIT");
for (const [k, p] of [["lid", a], ["cam", b2]]) writeFileSync(`out/d3-${k}.png`, encodePNG(p.w, p.h, p.data));
const comp = new Canvas(PANEL * 2 + 30, PANEL + 60, [255, 255, 255]);
comp.text(10, 8, "3D BEV - GT-DERIVED ORACLE VIEW (NOT FROM CAMERA/LIDAR DATA) | LANE LINES FROM MAP DATA, NO GRID", T.text, 1);
comp.blit(a, 10, 36);
comp.blit(b2, PANEL + 20, 36);
writeFileSync("out/d3-composite.png", encodePNG(comp.w, comp.h, comp.data));
console.log("写出: out/d3-*.png");
// ---------------- 附加：前方车队是否被最近一辆挡住 ----------------
console.log("\n=== 前方车辆的可观测性（同一车道队列）===");
const eCars = snap.traffic
  .map((v) => { const e = worldToEgo(v.x, v.z); return { v, e, d: Math.hypot(e.right, e.ahead) }; })
  .filter((x) => x.e.ahead > 0 && Math.abs(x.e.right) < 4 && x.d < 60)
  .sort((a, b) => a.e.ahead - b.e.ahead);
console.log("  同车道前方车辆（按距离）:");
for (const x of eCars) {
  console.log(`    ${x.v.id.padEnd(12)} ahead ${x.e.ahead.toFixed(1).padStart(5)}m  LiDAR可见=${lidTags.has(x.v.id) ? "是" : "**否（被前车挡住）**"}  相机可见=${camFrontTags.has(x.v.id) ? "是" : "否"}`);
}
if (eCars.length) {
  const nearest = eCars[0];
  const behind = eCars.slice(1);
  const lidVisibleBehind = behind.filter((x) => lidTags.has(x.v.id)).length;
  console.log(`\n  最近一辆 ${nearest.v.id}（${nearest.e.ahead.toFixed(1)}m）在 LiDAR 里可见=${lidTags.has(nearest.v.id)}`);
  console.log(`  它后面还有 ${behind.length} 辆，其中 LiDAR 能看到 ${lidVisibleBehind} 辆  <- 看不到的就是被前车遮挡`);
  console.log(`  相机能看到后面 ${behind.filter((x) => camFrontTags.has(x.v.id)).length} 辆（相机在 1.8m 高，可以越过前车车顶看到更远的车）`);
}