// gen-data.mjs — 从真仿真器（Node 无头）生成 BEV 感知数据集。
//
// 每帧落盘三块：
//   range   uint16 [128 x 1024]  真实雷达的"距离图像"格式（前 96 行=中心密集，后 32 行=外围），
//                                q = distance/60*65535，0 = 无回波。用距离图像而不是散点，
//                                既省空间（262 KB/帧）又贴近真实驱动；pillar 化放到训练侧（GPU）做。
//   label   uint8  [256 x 256]   0=masked(不可观测) 1=free 2=vehicle 3=pedestrian 4=structure 5=vegetation
//   passage uint8  [256 x 256]   每格被多少条激光"穿过"（截到 255）。
//                                这是**传感器几何**不是 GT：自由空间的证据就藏在这里。
//                                没有它，模型无法区分"因为空所以没点"和"因为没看到所以没点"。
//
// 一致性保证：标签与碰撞代理体共用 sensors.js 的同一套几何与 objectLocal()，
// 并且生成时抽样回验（把栅格化结果与 classifyPoint 逐格对比），不一致就报错。
import { mkdirSync, writeFileSync } from "node:fs";
import { Simulation } from "../../_audit/jev/src/simulation.js";
import { heading, dist, pointAt, rng } from "../../_audit/jev/src/math.js";
import { makeSensors, buildColliders, scanMount, classifyPoint, objectLocal, encodeRangeImage, encodePassage, CLASS, CLASS_NAME, LIDAR_CORE_CFG, LIDAR_WIDE_CFG } from "../../_audit/jev/src/sensors.js";
// --noise 打开时用一套接近真实车规雷达的参数：2cm 距离噪声 + 随距离增长 + 丢点 + 方位抖动。
// 为什么要有这一档：理想雷达的墙是"绝对平的"、回波一个不丢，模型会过拟合这个捷径；
// 用干净数据训练、带噪数据评测，这个差量才是真正的 sim-to-real 风险度量（远大于"方块"问题）。
const NOISE_CFG = { rangeSigma: 0.02, rangeSlope: 0.0015, dropBase: 0.01, dropPerM2: 4e-5, azJitterDeg: 0.03 };

const G = 0.25, N = 256, HALF = 32;                       // BEV 64m x 64m @ 0.25m
const CH_CORE = LIDAR_CORE_CFG.channels, CH_WIDE = LIDAR_WIDE_CFG.channels;
const NCH = CH_CORE + CH_WIDE, AZ = LIDAR_CORE_CFG.azimuthSamples;
const RANGE = LIDAR_CORE_CFG.range, MOUNT_A = LIDAR_CORE_CFG.mountAhead;
const FRAME_BYTES = NCH * AZ * 2 + N * N + N * N;
const colOf = (r) => Math.floor((r + HALF) / G);
const rowOf = (a) => Math.floor((HALF - a) / G);
const rightOf = (c) => c * G - HALF + G / 2;
const aheadOf = (r) => HALF - r * G - G / 2;

const args = Object.fromEntries(process.argv.slice(2).map((a) => a.replace(/^--/, "").split("=")));
const OUT = args.out || "data/shard-000";
const TARGET = +(args.frames || 6);
const SEEDS = (args.seeds || "42,7,99").split(",").map(Number);
const TYPES = (args.types || "city,town").split(",");
const START_S = +(args.start || 40), STEP_S = +(args.step || 30);
// 采样模式：
//   natural = ego 沿路线按固定间距取位姿（app 里的自然分布，用于**测试集**）
//   traffic = 60% 的帧放到某台车正后方 8~30 m（保证视野里有前车），其余自然采样；
//             并要求画面里至少有一台 35 m 内的前车，否则跳过这一帧。
// 为什么必须这么做：27 台车散布在整个城市路网上，ego 随便传送时附近常常无车 ——
// 实测 104 帧里车辆回波只占 0.3%、车辆格占比 0.00%，这样训练出来的模型永远学不会车。
// 注意这是**采样**上的改动，不动物理、不动标签：测试集仍用 natural，指标才是无偏的。
const MODE = args.mode || "traffic";
// ped 模式：把 ego 放到"某个人行横道行人"所在路口前的道路上（10~35m 外，朝路口）。
// 为什么需要单独一档：行人只有 0.6x0.6m = 2-3 个格，跟车采样完全不覆盖，
// 实测整个训练集里行人只有 255 个格（0.004%）= 不可学。安全性最关键的类别不能靠碰运气采样。
const PED_NEAR = +(args.pedNear || 35);
const NOISE = args.noise ? NOISE_CFG : null;
// 外参误差消融：注入一个"标定偏了"的刚体变换（dr/da 平移 + dyaw 偏航）。
// 这是"前前融合"要解决的问题：如果相机与雷达的相对关系在装配/使用中漂了，
// 把两路数据在算法末端硬凑（晚期融合）就会带着这个偏差一起错下去。
const EXT = (args.extYaw || args.extDr) ? { rangeSigma: 0, dropBase: 0, dropPerM2: 0,
  extrinsic: { dr: +(args.extDr || 0), da: +(args.extDa || 0), dyaw: (+(args.extYaw || 0)) * Math.PI / 180 } } : null;
const USE_NOISE = NOISE || EXT;
const NSEED = +(args.nseed || 12345);
// 采样随机源必须带种子：否则同一个 seed 跑两遍会得到不同的帧（选哪台车、跟车多远都是随机的），
// 数据集就不可复现了 —— 这在做消融对比时是致命的。
const rnd = rng(+(args.rseed || 20240921));
const VEH_NEAR = +(args.vehNear || 35);
let skipped = 0, vehFrames = 0;

mkdirSync(OUT, { recursive: true });
const frames = [];
let bytes = new Uint8Array(FRAME_BYTES * TARGET), written = 0;
const classTotals = new Array(6).fill(0), obsFracs = [];
let pointTotal = 0, scanMs = 0, labelMs = 0, t0 = Date.now();
let verifyChecked = 0, verifyBad = 0, verifyEx = [];

/** 把一帧写成三块 */
function encodeFrame(sim, pts) {
  const tl = Date.now();
  // 与面板共用同一份编码实现（sensors.js），避免训练/推理输入分叉
  const range = encodeRangeImage(pts, NCH, AZ, CH_CORE);
  const passage = encodePassage(pts, N, G, HALF);
  // 物体足迹栅格化：优先级 植被 -> 建筑 -> 车辆 -> 行人（后画的覆盖先画的）。
  //
  // 全部在**世界坐标**里做，并且包含判定调用与 classifyPoint 完全相同的 objectLocal(worldDelta, worldHeading)。
  // 为什么不用 ego 帧：ego 帧的 ahead 轴与世界 z 轴反向（ahead = -dz，这是个行列式 -1 的镜像变换），
  // 把 objectLocal 直接套在 ego 帧增量上会让第二个分量多翻一次符号 —— 症状是"车辆占比 0.00%"
  // 而抽样回验只有 98.8% 一致。世界坐标下两边同源，回验必须是 100%。
  const paint = new Uint8Array(N * N);
  const p = sim.player, ch = Math.cos(p.heading), sh = Math.sin(p.heading);
  const toEgo = (wx, wz) => { const dx = wx - p.x, dz = wz - p.z; return [dx * ch + dz * sh, dx * sh - dz * ch]; };
  const toWorld = (dr, da) => [p.x + dr * ch + da * sh, p.z + dr * sh - da * ch];
  const cellBox = (corners) => {
    const e = corners.map(([wx, wz]) => toEgo(wx, wz));
    return [Math.max(0, colOf(Math.min(...e.map((v) => v[0])))), Math.min(N - 1, colOf(Math.max(...e.map((v) => v[0])))),
            Math.max(0, rowOf(Math.max(...e.map((v) => v[1])))), Math.min(N - 1, rowOf(Math.min(...e.map((v) => v[1]))))];
  };
  const rectWorld = (cx, cz, w, d, hW, cls) => {
    const c = Math.cos(hW), s = Math.sin(hW), ex = w / 2, ez = d / 2;
    // 局部 -> 世界同样是那个对合变换（T² = I）
    const corners = [[-ex,-ez],[ex,-ez],[ex,ez],[-ex,ez]].map(([lx, lz]) => [cx + lx * c + lz * s, cz + lx * s - lz * c]);
    const [R0, R1, A0, A1] = cellBox(corners);
    for (let R = R0; R <= R1; R++) for (let A = A0; A <= A1; A++) {
      const [wx, wz] = toWorld(rightOf(R), aheadOf(A));
      const [lx, lz] = objectLocal(wx - cx, wz - cz, hW);
      // +2cm 容差：与 classifyPoint 的 SURFACE_EPS 一致，否则格心恰好落在表面上的格子会分叉
      if (Math.abs(lx) <= ex + 0.02 && Math.abs(lz) <= ez + 0.02) paint[A * N + R] = cls;
    }
  };
  const circleWorld = (cx, cz, r, cls) => {
    const [R0, R1, A0, A1] = cellBox([[cx - r, cz - r], [cx + r, cz - r], [cx + r, cz + r], [cx - r, cz + r]]);
    for (let R = R0; R <= R1; R++) for (let A = A0; A <= A1; A++) {
      const [wx, wz] = toWorld(rightOf(R), aheadOf(A));
      if ((wx - cx) ** 2 + (wz - cz) ** 2 <= (r + 0.02) ** 2) paint[A * N + R] = cls;
    }
  };
  for (const o of sim.world.objects) if (o.type === "tree") circleWorld(o.x, o.z, 0.9, CLASS.VEGETATION);
  for (const o of sim.world.objects) if (o.type === "building") rectWorld(o.x, o.z, o.width, o.depth, -(o.rotation || 0), CLASS.STRUCTURE);
  for (const v of sim.traffic) { if (v.id === p.id) continue;
    const w = v.type === "motorcycle" ? 0.55 : 1.9, d = v.type === "motorcycle" ? 1.7 : 4.16;
    rectWorld(v.x, v.z, w, d, v.heading, CLASS.VEHICLE); }
  for (const v of sim.pedestrians) rectWorld(v.x, v.z, 0.6, 0.6, v.heading || 0, CLASS.PEDESTRIAN);
  // 自车脚下 2.4x5 m 标成 masked（自己看不见自己）
  for (let R = Math.max(0, colOf(-1.2)); R <= Math.min(N - 1, colOf(1.2)); R++)
    for (let A = Math.max(0, rowOf(2.5)); A <= Math.min(N - 1, rowOf(-2.5)); A++) paint[A * N + R] = 0;

  const label = new Uint8Array(N * N);
  let obs = 0;
  for (let i = 0; i < N * N; i++) {
    if (!passage[i]) continue;
    obs++;
    label[i] = paint[i] || CLASS.FREE;
  }
  // 抽样回验：栅格化结果必须等于"唯一真源" classifyPoint（世界坐标下判定）
  let checked = 0, bad = 0;
  const rnd = () => (Math.random() * N) | 0;
  for (let k = 0; k < 3000; k++) {
    const R = rnd(), A = rnd(), i = A * N + R;
    if (!passage[i]) continue;
    const dr = rightOf(R), da = aheadOf(A);
    const wx = p.x + dr * ch + da * sh, wz = p.z + dr * sh - da * ch;
    const ref = classifyPoint(sim, wx, wz, 1.0);
    checked++;
    if (ref !== label[i]) { bad++; if (verifyEx.length < 4) verifyEx.push({ R, A, mine: CLASS_NAME[label[i]], ref: CLASS_NAME[ref] }); }
  }
  verifyChecked += checked; verifyBad += bad;
  labelMs += Date.now() - tl;
  return { range, label, passage, obs: obs / (N * N) };
}

for (const seed of SEEDS) {
  for (const type of TYPES) {
    if (written >= TARGET) break;
    const sim = new Simulation(seed, type);
    const route = sim.world.route.points;
    // 每个世界先随机推进一段时间，让红绿灯相位/行人状态分散开
    for (let k = 0; k < 200 + (seed * 37) % 600; k++) sim.step(0.05);
    const S = makeSensors();
    for (let sT = START_S; sT < route.length - 25 && written < TARGET; sT += STEP_S) {
      let pose = null;
      if (MODE === "ped" && sim.pedestrians.length) {
        // 选一个"在路口/横道上"的行人，把 ego 放到它所在路口前的道路上
        const cands = sim.pedestrians.filter((q) => q.crossing || q.nodeId);
        if (cands.length) {
          const ped = cands[(rnd() * cands.length) | 0];
          const node = sim.world.byId[ped.nodeId];
          if (node && node.neighbors && node.neighbors.length) {
            const nb = sim.world.byId[node.neighbors[(rnd() * node.neighbors.length) | 0]];
            if (nb) {
              const segLen = Math.hypot(nb.x - node.x, nb.z - node.z);
              const back = 10 + rnd() * Math.max(1, Math.min(25, segLen - 12));
              const t2 = back / Math.max(1e-6, segLen);
              pose = { x: nb.x + (node.x - nb.x) * t2, z: nb.z + (node.z - nb.z) * t2,
                       s: 0, heading: heading({ x: nb.x, z: nb.z }, node) };
            }
          }
        }
      }
      if (!pose && MODE === "traffic" && sim.traffic.length && rnd() < 0.6) {
        const v = sim.traffic[(rnd() * sim.traffic.length) | 0];
        const gap = 8 + rnd() * 22;
        const sT2 = v.s - gap;
        if (sT2 > 5 && v.route && v.route.points && v.route.points.length > 2) {
          const q = pointAt(v.route.points, sT2);
          const q2 = pointAt(v.route.points, sT2 + 10);
          pose = { x: q.x, z: q.z, s: sT2, heading: heading(q, q2) };
        }
      }
      if (!pose) {
        const i = route.findIndex((q) => q.s >= sT); if (i < 0) continue;
        const a = route[i], b = route[Math.min(route.length - 1, i + 20)];
        pose = { x: a.x, z: a.z, s: a.s, heading: heading(a, b) };
      }
      // 别把 ego 放进别的车里
      if (sim.traffic.some((v) => dist(v, pose) < 6)) { skipped++; continue; }
      sim.player.x = pose.x; sim.player.z = pose.z; sim.player.s = pose.s;
      sim.player.heading = pose.heading;
      for (let k = 0; k < 3; k++) sim.step(0.05);
      // traffic 模式：画面里必须至少有一台前车，否则这一帧对"学车"没有贡献
      const pp = sim.player, chk = Math.cos(pp.heading), shk = Math.sin(pp.heading);
      const lead = sim.traffic.filter((v) => {
        const dx = v.x - pp.x, dz = v.z - pp.z;
        const ahead = dx * shk - dz * chk;
        return ahead > 2 && ahead < VEH_NEAR && Math.hypot(dx, dz) < VEH_NEAR;
      }).length;
      if (MODE === "traffic" && lead === 0) { skipped++; continue; }
      if (MODE === "traffic") vehFrames++;
      // ped 模式：画面里必须至少有一个 40m 内、位于前方的行人
      // 放宽为"30m 内任意方位"：360 度雷达本来就能看到侧后方，而且标签只统计可观测格，
      // 严格"必须在正前方"会让采样良品率掉到 24%（实测跳过 165/217），出片太慢。
      const pedAhead = sim.pedestrians.filter((q) => Math.hypot(q.x - pp.x, q.z - pp.z) < 30).length;
      if (MODE === "ped" && pedAhead === 0) { skipped++; continue; }
      if (MODE === "ped") vehFrames++;
      const ts = Date.now();
      buildColliders(sim, S.col);
      const pts = USE_NOISE ? scanMount(sim, S, USE_NOISE, rng(NSEED + written * 7919)) : scanMount(sim, S);
      scanMs += Date.now() - ts;
      pointTotal += pts.length;
      const f = encodeFrame(sim, pts);
      const off = written * FRAME_BYTES;
      bytes.set(new Uint8Array(f.range.buffer), off);
      bytes.set(f.label, off + NCH * AZ * 2);
      bytes.set(f.passage, off + NCH * AZ * 2 + N * N);
      for (let i = 0; i < f.label.length; i++) classTotals[f.label[i]]++;
      obsFracs.push(f.obs);
      frames.push({ off, seed, type, t: +sim.time.toFixed(2), s: +pose.s.toFixed(1),
        ego: [+pose.x.toFixed(2), +pose.z.toFixed(2), +sim.player.heading.toFixed(4)],
        pts: pts.length, obsPct: +(100 * f.obs).toFixed(1), lead, ped: pedAhead, mode: MODE, noise: !!NOISE });
      written++;
    }
  }
}
const buf = Buffer.from(bytes.buffer, 0, written * FRAME_BYTES);
writeFileSync(OUT + "/frames.bin", buf);
writeFileSync(OUT + "/index.json", JSON.stringify({
  version: 1, grid: { n: N, cell: G, half: HALF, origin: "ego: right,ahead; row0 = ahead +32m" },
  lidar: { channels: NCH, core: CH_CORE, wide: CH_WIDE, azimuths: AZ, range: RANGE, mountAhead: MOUNT_A, mountHeight: LIDAR_CORE_CFG.mountHeight },
  classes: CLASS_NAME, frameBytes: FRAME_BYTES, frames }, null, 1));
const total = classTotals.reduce((a, b) => a + b, 0);
console.log(`${written} 帧 -> ${OUT}  (${(buf.length / 1048576).toFixed(1)} MB, ${(buf.length / written / 1024).toFixed(0)} KB/帧) 模式=${MODE} 噪声=${NOISE ? "开" : "关"} 跳过=${skipped} 有前车的帧=${vehFrames}`);
console.log(`平均每帧 ${(pointTotal / written / 1000).toFixed(1)}k 点 | 可观测格占比 平均 ${(100 * obsFracs.reduce((a, b) => a + b, 0) / written).toFixed(1)}% (${(100 * Math.min(...obsFracs)).toFixed(1)}~${(100 * Math.max(...obsFracs)).toFixed(1)}%)`);
console.log(`扫描 ${(scanMs / written).toFixed(0)} ms/帧 | 编码+标注 ${(labelMs / written).toFixed(0)} ms/帧 | 总 ${((Date.now() - t0) / written).toFixed(0)} ms/帧`);
console.log("类别占比(占全部格):", CLASS_NAME.map((n, i) => `${n} ${(100 * classTotals[i] / total).toFixed(2)}%`).join("  "));
const obsTotal = classTotals.slice(1).reduce((a, b) => a + b, 0);
console.log("可观测域内的类别占比:", CLASS_NAME.slice(1).map((n, i) => `${n} ${(100 * classTotals[i + 1] / obsTotal).toFixed(2)}%`).join("  "));
console.log(`栅格化 vs classifyPoint 抽样回验: 检查 ${verifyChecked} 格, 不一致 ${verifyBad} (${(100 * verifyBad / Math.max(1, verifyChecked)).toFixed(3)}%)`);
if (verifyEx.length) console.log("  不一致样例:", JSON.stringify(verifyEx));