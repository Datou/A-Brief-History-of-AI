// check-serve-v2.mjs — 端到端核对推理服务（要求 ③）：
//   ① GET /health 报的类别表必须与 sensors.js 的 CLASS_NAME 逐字一致；
//   ② POST /bev2（不带相机图 -> 走 LiDAR-only 路径）响应必须是 131072 字节 = 语义 65536 + 占据 65536；
//   ③ 用分片里的真值标签在这几帧上现算逐类 IoU / 占据混淆矩阵 —— 这是**服务真跑出来的**数字，
//      不是训练脚本内部 evaluate 的数字（两者应当接近，但这条验的是"线上路径"）。
//   ④ POST /bev 仍要能用（回 65536 字节），旧客户端不能被打死。
// 用法: node check-serve-v2.mjs [分片目录] [帧数] [--cam]
import { readFileSync } from "node:fs";
import { join } from "node:path";

const dir = process.argv[2] || "data/v3/te-9401-city";
const nFrames = +(process.argv[3] || 12);
const withCam = process.argv.includes("--cam");
const N = 256, NCH = 128, AZ = 1024, FB = NCH * AZ * 2 + N * N + N * N;
const URL = process.env.BEV_URL || "http://127.0.0.1:8765";

const { CLASS_NAME } = await import("file:///D:/brilliant/_audit/jev/src/sensors.js");
const idx = JSON.parse(readFileSync(join(dir, "index.json"), "utf8"));
const buf = readFileSync(join(dir, "frames.bin"));

// ① /health
const health = await (await fetch(URL + "/health")).json();
const same = JSON.stringify(health.classes) === JSON.stringify(CLASS_NAME);
console.log("/health:", JSON.stringify(health));
console.log(`${same ? " OK  " : " FAIL"} /health.classes 与 sensors.js CLASS_NAME 一致`);

const names = CLASS_NAME, K = names.length;
const inter = new Array(K).fill(0), uni = new Array(K).fill(0);
const occConf = [[0, 0], [0, 0]];      // [gt][pred]，gt: 0=free 1=occupied（只看可观测域）
let n = 0, len2ok = 0, len1ok = 0, tSum = 0;
for (let f = 0; f < Math.min(nFrames, idx.frames.length); f++) {
  const m = idx.frames[f];
  const off = m.off;
  const range = buf.subarray(off, off + NCH * AZ * 2);
  // 落盘顺序是 range | label | passage（bev_common.load_labels 同样口径）
  const label = buf.subarray(off + NCH * AZ * 2, off + NCH * AZ * 2 + N * N);
  const passage = buf.subarray(off + NCH * AZ * 2 + N * N, off + NCH * AZ * 2 + 2 * N * N);
  const body = Buffer.concat([range, passage]);
  const t0 = Date.now();
  const r = await fetch(URL + "/bev2", { method: "POST", body });
  const ab = Buffer.from(await r.arrayBuffer());
  tSum += Date.now() - t0;
  if (ab.length === 2 * N * N) len2ok++;
  const sem = ab.subarray(0, N * N), occ = ab.subarray(N * N, 2 * N * N);
  // 语义：只在可观测域（passage>0）上算
  for (let i = 0; i < N * N; i++) {
    if (!passage[i]) continue;
    const g = label[i], p = sem[i];
    if (g === p) { inter[g]++; uni[g]++; } else { uni[g]++; uni[p]++; }
    if (g >= 1) { const gi = g === 1 ? 0 : 1, pi = occ[i] === 1 ? 0 : 1; occConf[gi][pi]++; }
  }
  n++;
  // ④ 旧接口
  const r1 = await fetch(URL + "/bev", { method: "POST", body });
  const ab1 = Buffer.from(await r1.arrayBuffer());
  if (ab1.length === N * N) len1ok++;
}
console.log(`\n帧数 ${n}  平均往返 ${(tSum / n).toFixed(0)} ms/帧`);
console.log(`${len2ok === n ? " OK  " : " FAIL"} /bev2 响应长度 131072（${len2ok}/${n}）`);
console.log(`${len1ok === n ? " OK  " : " FAIL"} /bev 响应长度 65536（${len1ok}/${n}）`);
console.log("\n逐类 IoU（服务输出 vs 分片真值，仅可观测域）:");
let sum = 0, cnt = 0;
for (let c = 1; c < K; c++) {
  const iou = inter[c] / Math.max(1, uni[c]);
  if (c > 1) { sum += iou; cnt++; }
  console.log(`  ${names[c].padEnd(14)} ${iou.toFixed(4)}   (真值格 ${inter[c] + (uni[c] - inter[c] - (uni[c] - inter[c]))})`);
}
console.log(`  mIoU(不含 free) = ${(sum / Math.max(1, cnt)).toFixed(4)}`);
const oTot = occConf.flat().reduce((a, b) => a + b, 0);
const oAcc = (occConf[0][0] + occConf[1][1]) / Math.max(1, oTot);
console.log(`\n占据混淆矩阵 [gt][pred] = ${JSON.stringify(occConf)}  准确率 ${oAcc.toFixed(4)}（可观测域 ${oTot} 格）`);
