// visible-domain.mjs — 前视相机到底能"看见"BEV 网格里的哪些格子？
// 这决定了：相机路线的 BEV 分数该怎么评，unknown 通道该占多大比例。
//
// 运行：node visible-domain.mjs
//
// 相机模型：针孔。相机挂在 ego 帧 (right=0, ahead=camAhead, up=camHeight)，
// 向下俯仰 pitch 度。ego 帧 +right 右、+ahead 前、+up 上。
// 世界/ego 坐标约定见 03-interface-spec.md。

function makeCamera({ width = 640, height = 360, hfovDeg = 90, camHeight = 1.8, camAhead = 1.2, pitchDeg = 0 }) {
  const f = (width / 2) / Math.tan((hfovDeg * Math.PI) / 360); // 焦距（像素）
  const theta = (pitchDeg * Math.PI) / 180;
  return {
    width, height, f, theta, camHeight, camAhead,
    // 地面点在 ego 帧 (r, a) 是否落在图像内
    visible(r, a) {
      const vR = r;                        // 相对相机的 right
      const vU = -this.camHeight;          // 相对相机的 up
      const vA = a - this.camAhead;        // 相对相机的 ahead
      const Z = this.camHeight * Math.sin(this.theta) + vA * Math.cos(this.theta);
      if (Z <= 0.05) return false;         // 在相机后方或在焦平面上
      const Y = -this.camHeight * Math.cos(this.theta) + vA * Math.sin(this.theta);
      const u = (this.f * vR) / Z;
      const v = (this.f * Y) / Z;
      return Math.abs(u) <= this.width / 2 && Math.abs(v) <= this.height / 2;
    },
  };
}

function observableMask(cam, { sizeM, cellM, aheadMin = 0 }) {
  const n = Math.round(sizeM / cellM);
  const half = sizeM / 2;
  const mask = [];
  let total = 0, seen = 0, fwdTotal = 0, fwdSeen = 0, rearTotal = 0, rearSeen = 0;
  const maxAhead = aheadMin + sizeM;
  for (let ia = 0; ia < n; ia++) {
    const row = [];
    for (let ir = 0; ir < n; ir++) {
      const r = -half + cellM * (ir + 0.5);
      const a = aheadMin + cellM * (ia + 0.5);
      const ok = cam.visible(r, a);
      row.push(ok);
      total++; if (ok) seen++;
      if (a >= 0) { fwdTotal++; if (ok) fwdSeen++; } else { rearTotal++; if (ok) rearSeen++; }
    }
    mask.push(row);
  }
  return { mask, n, total, seen, fwdTotal, fwdSeen, rearTotal, rearSeen };
}

function ascii(mask, n) {
  // 行 = ahead 由远到近（图像上方为远），列 = right 由左到右
  const lines = [];
  const step = n > 40 ? Math.ceil(n / 40) : 1;
  for (let ia = n - 1; ia >= 0; ia -= step) {
    let line = "";
    for (let ir = 0; ir < n; ir += step) line += mask[ia][ir] ? "#" : ".";
    lines.push(line);
  }
  return lines;
}

const cam = makeCamera({});
console.log("=== 相机模型 ===");
console.log(`  640x360, 水平 FOV 90 度 -> 焦距 f = ${cam.f.toFixed(1)} px`);
const vfov = 2 * Math.atan((360 / 2) / cam.f) * 180 / Math.PI;
console.log(`  垂直 FOV = ${vfov.toFixed(1)} 度`);
const nearGround = cam.camHeight / Math.tan(vfov * Math.PI / 360);
console.log(`  俯仰 0 时，图像下边缘落到地面 at ahead = ${nearGround.toFixed(2)} m（更近的地面看不见）`);
console.log(`  => 自车脚下那一圈（比 ${(nearGround - cam.camAhead).toFixed(2)} m 更近）永远观测不到`);

console.log("\n=== 各种 BEV 配置的前方可观测比例 ===");
console.log("  配置(前方 range x 宽, 分辨率)      格子数   可观测   前方可观测   后方可观测");
const configs = [
  { sizeM: 40, cellM: 0.5 },
  { sizeM: 40, cellM: 0.25 },
  { sizeM: 80, cellM: 0.5 },
  { sizeM: 80, cellM: 0.25 },
];
for (const cfg of configs) {
  const m = observableMask(cam, { sizeM: cfg.sizeM, cellM: cfg.cellM, aheadMin: 0 });
  const pct = (a, b) => b ? ((100 * a) / b).toFixed(1) + "%" : "-";
  console.log(
    `  ${String(cfg.sizeM).padStart(3)} m x ${String(cfg.sizeM).padStart(3)} m @ ${String(cfg.cellM).padStart(4)} m` +
    `   ${String(m.total).padStart(7)}   ${pct(m.seen, m.total).padStart(7)}   ${pct(m.fwdSeen, m.fwdTotal).padStart(10)}   ${pct(m.rearSeen, m.rearTotal).padStart(10)}`,
  );
}

console.log("\n=== 前向 +-40 m / 80 m 宽 @ 0.5 m 的可观测掩膜（# 可见，. 不可见） ===");
const m40 = observableMask(cam, { sizeM: 40, cellM: 0.5, aheadMin: 0 });
for (const line of ascii(m40.mask, m40.n)) console.log("  " + line);
console.log("  （图像上方 = 远处，下方 = 车前）");

console.log("\n=== 结论数据 ===");
const full = observableMask(cam, { sizeM: 80, cellM: 0.25, aheadMin: -40 });
console.log(`  按 03-interface-spec.md 的 80m x 80m 协议（车前后各 40 m）：`);
console.log(`    总格子 ${full.total}，可观测 ${full.seen}（${((100 * full.seen) / full.total).toFixed(1)}%）`);
console.log(`    后方 ${full.rearTotal} 格中可观测 ${full.rearSeen} 格`);
console.log(`    => 相机路线的 BEV 分数必须只在「可观测域」上算，其余格子允许并应当是 unknown(255)`);

// 量化：把"允许 unknown"写成协议要求
const frac40 = (100 * m40.seen) / m40.total;
console.log(`\n  若强制要求相机模型填满 40m x 40m 全部格子：`);
console.log(`    它最多只能答对 ${frac40.toFixed(1)}% 的格子，剩下 ${(100 - frac40).toFixed(1)}% 只能靠猜 ——`);
console.log(`    而"猜"会同时污染 IoU（假阳性）与训练信号（模型学到瞎填）。`);