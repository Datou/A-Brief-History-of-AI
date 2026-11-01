// data-stats.mjs — 汇总 data/v3 各分片的逐类格数，并回答"稀有类到底有多少监督信号"：
// 每个类出现在多少帧里、平均每帧多少格。训练前必须先看这个，否则会花半小时训一个学不到的类。
import { readFileSync, readdirSync, existsSync, statSync } from "node:fs";
import { join } from "node:path";

const root = process.argv[2] || "data/v3";
const N = 256, NCH = 128, AZ = 1024, FB = NCH * AZ * 2 + N * N + N * N;
const dirs = readdirSync(root).map((d) => join(root, d)).filter((d) => existsSync(join(d, "index.json")));
const names = JSON.parse(readFileSync(join(dirs[0], "index.json"), "utf8")).classes;
const total = new Array(names.length).fill(0);
const framesWith = new Array(names.length).fill(0);
let frames = 0, obsSum = 0, bbox = {};
for (const d of dirs) {
  const idx = JSON.parse(readFileSync(join(d, "index.json"), "utf8"));
  const buf = readFileSync(join(d, "frames.bin"));
  const n = Math.floor(buf.length / FB);
  const cnt = new Array(names.length).fill(0);
  let obs = 0;
  for (let f = 0; f < n; f++) {
    const off = f * FB + NCH * AZ * 2;
    const seen = new Set();
    for (let i = 0; i < N * N; i++) { const v = buf[off + i]; cnt[v]++; if (v > 0) obs++; if (v > 1) seen.add(v); }
    for (const v of seen) framesWith[v]++;
    frames++;
  }
  for (let i = 0; i < names.length; i++) total[i] += cnt[i];
  obsSum += obs;
  const t = idx.frames[0] ? idx.frames[0].type : "?";
  bbox[t] = (bbox[t] || 0) + n;
  console.log(`${d.split(/[\\/]/).pop().padEnd(22)} ${String(n).padStart(3)} 帧  ` +
    names.slice(1).map((nm, i) => `${nm.slice(0, 4)}:${cnt[i + 1]}`).join(" "));
}
console.log(`\n=== 合计 ${frames} 帧（${JSON.stringify(bbox)}），可观测格 ${(obsSum / 1e6).toFixed(2)}M ===`);
const obsAll = total.slice(1).reduce((a, b) => a + b, 0);
for (let i = 1; i < names.length; i++) {
  console.log(`  ${names[i].padEnd(14)} 格数 ${String(total[i]).padStart(8)}  占可观测 ${(100 * total[i] / obsAll).toFixed(3)}%  出现在 ${framesWith[i]}/${frames} 帧 (${(100 * framesWith[i] / frames).toFixed(1)}%)  平均 ${(total[i] / frames).toFixed(1)} 格/帧`);
}