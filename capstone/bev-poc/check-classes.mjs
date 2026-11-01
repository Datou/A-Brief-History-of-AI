// check-classes.mjs — 新类别表（9 类）的标签自检：
//   ① 各类别都真的被画出来了（计数 > 0）；② 栅格化结果与 classifyPoint 抽样逐格一致；
//   ③ 车道线是**连续**的细线（不是碎点）；④ 出一张标签图 + 点云图供人眼复核。
import { Simulation } from "../../_audit/jev/src/simulation.js";
import { rasterizeLabels, classifyPoint, CLASS, CLASS_NAME, makeSensors, buildColliders, scanMount, encodePassage } from "../../_audit/jev/src/sensors.js";
import { laneLines } from "../../_audit/jev/src/road-geometry.js";
import { pointAt, heading } from "../../_audit/jev/src/math.js";
import { encodePNG, Canvas } from "./png.mjs";
import { writeFileSync } from "node:fs";

const N = 256, G = 0.25, HALF = 32;
const PALETTE = [[20,24,34],[225,228,232],[255,90,60],[255,170,40],[60,140,255],[70,220,120],[255,60,220],[150,150,160],[90,160,90]];

for (const type of ["city", "highway"]) {
  const sim = new Simulation(42, type);
  for (let k = 0; k < 600; k++) sim.step(0.05);
  const route = sim.world.route.points;
  const q = pointAt(route, 140), q2 = pointAt(route, 150);
  sim.player.x = q.x; sim.player.z = q.z; sim.player.heading = heading(q, q2); sim.player.s = 140;
  for (let k = 0; k < 3; k++) sim.step(0.05);

  const lanes = laneLines(sim.world);
  const state = { objects: sim.world.objects, traffic: sim.traffic, pedestrians: sim.pedestrians, player: sim.player };
  const t0 = Date.now();
  const paint = rasterizeLabels(state, { n: N, cell: G, half: HALF, lanes });
  const ms = Date.now() - t0;

  const S = makeSensors();
  buildColliders(sim, S.col);
  const pts = scanMount(sim, S);
  const passage = encodePassage(pts, N, G, HALF);

  const cnt = new Array(CLASS_NAME.length).fill(0);
  const label = new Uint8Array(N * N);
  for (let i = 0; i < N * N; i++) { if (!passage[i]) continue; label[i] = paint[i] || CLASS.FREE; cnt[label[i]]++; }
  const obs = cnt.slice(1).reduce((a, b) => a + b, 0);
  console.log(`\n=== ${type}  seed42  s=140 ===`);
  console.log(`栅格化 ${ms} ms | 可观测格 ${(100 * obs / (N * N)).toFixed(1)}%`);
  console.log("可观测域内类别占比: " + CLASS_NAME.slice(1).map((n, i) => `${n} ${(100 * cnt[i + 1] / Math.max(1, obs)).toFixed(3)}%`).join("  "));

  // ② 与 classifyPoint 抽样对拍（用与 gen-data.mjs 相同的做法，样本加大到 4000）
  const p = sim.player, ch = Math.cos(p.heading), sh = Math.sin(p.heading);
  const rightOf = (c) => c * G - HALF + G / 2, aheadOf = (r) => HALF - r * G - G / 2;
  let checked = 0, bad = 0; const ex = [];
  let seed = 12345;
  const rnd = () => ((seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff);
  for (let k = 0; k < 4000; k++) {
    const R = (rnd() * N) | 0, A = (rnd() * N) | 0, i = A * N + R;
    if (!passage[i]) continue;
    const dr = rightOf(R), da = aheadOf(A);
    const wx = p.x + dr * ch + da * sh;
    const wz = p.z + dr * sh - da * ch;
    const ref = classifyPoint(sim, wx, wz, 1.0, lanes);
    checked++;
    if (ref !== label[i]) { bad++; if (ex.length < 6) ex.push({ R, A, mine: CLASS_NAME[label[i]], ref: CLASS_NAME[ref] }); }
  }
  console.log(`对拍: 检查 ${checked} 格, 不一致 ${bad} (${(100 * bad / Math.max(1, checked)).toFixed(3)}%)`);
  if (ex.length) console.log("  样例:", JSON.stringify(ex));

  // ③ 车道线的连通性：车道线格的邻居也应当是车道线（比例高 = 连续线而不是碎点）
  let laneCells = 0, withNeighbor = 0;
  for (let i = 0; i < N * N; i++) {
    if (label[i] !== CLASS.LANE_LINE) continue;
    laneCells++;
    const A = (i / N) | 0, R = i % N;
    let nb = 0;
    for (const [dr, da] of [[1,0],[-1,0],[0,1],[0,-1],[1,1],[-1,-1],[1,-1],[-1,1]]) {
      const r2 = R + dr, a2 = A + da;
      if (r2 < 0 || a2 < 0 || r2 >= N || a2 >= N) continue;
      if (label[a2 * N + r2] === CLASS.LANE_LINE) nb++;
    }
    if (nb > 0) withNeighbor++;
  }
  console.log(`车道线格 ${laneCells}，其中 ${(100 * withNeighbor / Math.max(1, laneCells)).toFixed(1)}% 有车道线邻居（连续线应 > 95%）`);

  // ④ 出图：标签 + 点云（同一个 BEV 网格），并排成一张
  const img = new Canvas(N * 2 + 8, N);
  for (let a = 0; a < N; a++) for (let r = 0; r < N; r++) {
    const x = N - 1 - r, y = a;                    // row0 = 前方 +32m，画在下方 -> 翻转
    const c = PALETTE[label[a * N + r]] || [255, 0, 0];
    img.set(x, y, [c[0], c[1], c[2], 255]);
    const cov = Math.min(1, passage[a * N + r] / 3);
    img.set(N + 8 + x, y, [40 + 200 * cov, 40 + 200 * cov, 40 + 200 * cov, 255]);
  }
  const file = `D:/brilliant/_scratch/labels9-${type}.png`;
  writeFileSync(file, encodePNG(img.w, img.h, img.data));
  console.log("出图", file);
}
console.log("\nDONE");