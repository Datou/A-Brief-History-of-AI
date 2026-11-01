// check-lanes.mjs — 10 类类别表（lane_dashed / lane_solid 拆开）的标签自检。
//
// 为什么要有：车道线按"能不能跨越"拆成两类，是**功能性**改动（虚线可跨越、实线不可）。
// 如果 kind 分流在"栅格化标签"与"逐点分类"两处写得不一致（或某一处把 edge 也画成虚线），
// 训练标签就会有一类系统性错误，而 loss 照降 —— 静默。这个脚本把三件事钉死：
//   ① CLASS_NAME 的 10 项与顺序（与 bev_common.CLS_NAMES 必须逐字相同）；
//   ② 栅格化标签里 lane_dashed 只来自 kind="divider"、lane_solid 只来自 "edge"/"median"
//      （用"只喂 divider"和"只喂 edge/median"两次栅格化互查）；
//   ③ rasterizeLabels 与 classifyPoint 在**全图**逐格对拍，并且把两个车道线类的差异单独统计。
import { Simulation } from "../../_audit/jev/src/simulation.js";
import { rasterizeLabels, classifyPoint, onLaneLine, laneClassOf, CLASS, CLASS_NAME, makeSensors, buildColliders, scanMount, encodePassage } from "../../_audit/jev/src/sensors.js";
import { laneLines } from "../../_audit/jev/src/road-geometry.js";
import { pointAt, heading } from "../../_audit/jev/src/math.js";
import { encodePNG, Canvas } from "./png.mjs";
import { writeFileSync } from "node:fs";

const N = 256, G = 0.25, HALF = 32;
const EXPECT = ["masked", "free", "vehicle", "motorcycle", "pedestrian",
                "lane_dashed", "lane_solid", "traffic_light", "structure", "vegetation"];
const PALETTE = [[20,24,34],[225,228,232],[255,90,60],[255,170,40],[60,140,255],
                 [70,220,120],[40,150,90],[255,60,220],[150,150,160],[90,160,90]];
let fails = 0;
const ok = (cond, msg) => { console.log(`  [${cond ? "PASS" : "FAIL"}] ${msg}`); if (!cond) fails++; };

console.log("=== ① 类别表 ===");
console.log("  CLASS_NAME ", JSON.stringify(CLASS_NAME));
ok(JSON.stringify(CLASS_NAME) === JSON.stringify(EXPECT), "10 项、顺序与约定一致");
ok(CLASS.LANE_DASHED === 5 && CLASS.LANE_SOLID === 6 && CLASS.TRAFFIC_LIGHT === 7 && CLASS.VEGETATION === 9,
   `CLASS 常量对齐 (dashed=${CLASS.LANE_DASHED} solid=${CLASS.LANE_SOLID})`);
ok(laneClassOf("divider") === CLASS.LANE_DASHED && laneClassOf("edge") === CLASS.LANE_SOLID &&
   laneClassOf("median") === CLASS.LANE_SOLID, "kind 映射: divider->dashed, edge/median->solid");
ok(laneClassOf("edge") !== laneClassOf("divider"), "两类确实不同（不是把 9 类改个名字）");
ok(onLaneLine(null, 0, 0) === 0, "onLaneLine(null) 返回 0（falsy，老布尔调用点不受影响）");

const CASES = [["city", 42], ["city", 7], ["town", 11], ["highway", 5]];
const totals = {}; for (const n of CLASS_NAME) totals[n] = 0;
let obsAll = 0;

for (const [type, seed] of CASES) {
  const sim = new Simulation(seed, type);
  for (let k = 0; k < 600; k++) sim.step(0.05);
  const route = sim.world.route.points;
  const s0 = type === "highway" ? 300 : 140;
  const q = pointAt(route, s0), q2 = pointAt(route, s0 + 10);
  sim.player.x = q.x; sim.player.z = q.z; sim.player.heading = heading(q, q2); sim.player.s = s0;
  for (let k = 0; k < 3; k++) sim.step(0.05);

  const lanes = laneLines(sim.world);
  const nKind = lanes.reduce((m, l) => (m[l.kind] = (m[l.kind] || 0) + 1, m), {});
  const state = { objects: sim.world.objects, traffic: sim.traffic, pedestrians: sim.pedestrians, player: sim.player };
  const opt = { n: N, cell: G, half: HALF };
  const paint = rasterizeLabels(state, { ...opt, lanes });
  const paintDash = rasterizeLabels(state, { ...opt, lanes: lanes.filter((l) => l.kind === "divider") });
  const paintSolid = rasterizeLabels(state, { ...opt, lanes: lanes.filter((l) => l.kind !== "divider") });

  const S = makeSensors(); buildColliders(sim, S.col);
  const passage = encodePassage(scanMount(sim, S), N, G, HALF);

  const cnt = new Array(CLASS_NAME.length).fill(0);
  let obs = 0;
  const label = new Uint8Array(N * N);
  for (let i = 0; i < N * N; i++) { label[i] = passage[i] ? (paint[i] || CLASS.FREE) : 0; if (passage[i]) { obs++; cnt[label[i]]++; } }
  obsAll += obs;
  for (let c = 0; c < CLASS_NAME.length; c++) totals[CLASS_NAME[c]] += cnt[c];

  const pct = (c) => (100 * cnt[c] / Math.max(1, obs)).toFixed(3);
  console.log(`\n=== ${type} seed${seed} ===  折线 ${JSON.stringify(nKind)}  可观测 ${(100 * obs / (N * N)).toFixed(1)}%`);
  console.log("  可观测域占比: " + CLASS_NAME.slice(1).map((n, i) => `${n} ${pct(i + 1)}%`).join("  "));

  // ② kind 分流：paint 里的 lane_dashed 格必须来自"只喂 divider"的那次，lane_solid 同理
  let dashCells = 0, dashFromDivider = 0, solidCells = 0, solidFromEdge = 0, wrong = 0;
  for (let i = 0; i < N * N; i++) {
    if (paint[i] === CLASS.LANE_DASHED) { dashCells++; if (paintDash[i] === CLASS.LANE_DASHED) dashFromDivider++; else wrong++; }
    if (paint[i] === CLASS.LANE_SOLID) { solidCells++; if (paintSolid[i] === CLASS.LANE_SOLID) solidFromEdge++; else wrong++; }
    if (paintDash[i] === CLASS.LANE_SOLID) wrong++;      // 只喂 divider 却画出实线 = 映射写反了
    if (paintSolid[i] === CLASS.LANE_DASHED) wrong++;    // 只喂 edge/median 却画出虚线
  }
  ok(dashCells > 0 && dashFromDivider === dashCells, `lane_dashed ${dashCells} 格全部来自 kind="divider"`);
  ok(solidCells > 0 && solidFromEdge === solidCells, `lane_solid ${solidCells} 格全部来自 kind="edge"/"median"`);
  ok(wrong === 0, `无跨类污染（${wrong} 格）`);

  // ③ rasterizeLabels vs classifyPoint 全图对拍
  const p = sim.player, ch = Math.cos(p.heading), sh = Math.sin(p.heading);
  const rightOf = (c) => c * G - HALF + G / 2, aheadOf = (r) => HALF - r * G - G / 2;
  let bad = 0; const badBy = {};
  for (let A = 0; A < N; A++) for (let R = 0; R < N; R++) {
    const i = A * N + R;
    if (!passage[i]) continue;
    const dr = rightOf(R), da = aheadOf(A);
    const ref = classifyPoint(sim, p.x + dr * ch + da * sh, p.z + dr * sh - da * ch, 1.0, lanes);
    if (ref !== label[i]) {
      bad++;
      const k = `${CLASS_NAME[label[i]]}->${CLASS_NAME[ref]}`;
      badBy[k] = (badBy[k] || 0) + 1;
    }
  }
  const badLane = Object.entries(badBy).filter(([k]) => k.includes("lane_")).reduce((a, [, v]) => a + v, 0);
  console.log(`  对拍: 全图 ${obs} 格, 不一致 ${bad} (${(100 * bad / Math.max(1, obs)).toFixed(3)}%)` +
              (bad ? "  " + JSON.stringify(badBy) : ""));
  ok(badLane === 0, `两个车道线类**零**不一致（车道线相关的差异 ${badLane} 格）`);

  // onLaneLine 直接采样：折线中点上必须返回对应类别
  let probeOk = 0, probeN = 0;
  for (const l of lanes) {
    const a = l.pts[(l.pts.length / 2) | 0];
    probeN++; if (onLaneLine(lanes, a.x, a.z) === laneClassOf(l.kind)) probeOk++;
  }
  ok(probeOk === probeN, `折线中点分类正确 ${probeOk}/${probeN}（divider->5 / edge,median->6）`);

  if (type === "city" && seed === 42) {
    const img = new Canvas(N, N);
    for (let a = 0; a < N; a++) for (let r = 0; r < N; r++) {
      const c = PALETTE[label[a * N + r]] || [255, 0, 0];
      img.set(N - 1 - r, a, [c[0], c[1], c[2], 255]);
    }
    const f = "D:/brilliant/_scratch/labels10-city.png";
    writeFileSync(f, encodePNG(img.w, img.h, img.data));
    console.log("  出图", f, "（lane_dashed 亮绿 [70,220,120] / lane_solid 深绿 [40,150,90]）");
  }
}

console.log("\n=== 汇总（4 个场景，可观测域）===");
for (const n of CLASS_NAME.slice(1)) console.log(`  ${n.padEnd(14)} ${(100 * totals[n] / Math.max(1, obsAll)).toFixed(3)}%`);
const d = 100 * totals.lane_dashed / Math.max(1, obsAll), s = 100 * totals.lane_solid / Math.max(1, obsAll);
console.log(`\n两条车道线合计 ${(d + s).toFixed(3)}%（dashed ${d.toFixed(3)}% / solid ${s.toFixed(3)}%）`);
ok(totals.lane_dashed > 0 && totals.lane_solid > 0, "两个车道线类在多个世界里都非空");
console.log(fails === 0 ? "\nPASS" : `\nFAIL (${fails} 项)`);
process.exit(fails === 0 ? 0 : 1);
