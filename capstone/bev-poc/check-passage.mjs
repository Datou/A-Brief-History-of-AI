// check-passage.mjs — 用**真 JS** 的 encodePassage 生成参考通过图，供 check-passage.py 逐格对拍。
//
// 为什么要 Node 跑一遍：服务端要在 GPU 上重算 passage，唯一真源是 sensors.js 的 encodePassage
// （capture-fusion 与 gen-data 都在用它）。只按注释复刻容易"看着一样"却差几格，所以直接调真函数。
// 同时把分片里**落盘的 passage** 也读出来一起比 —— 那是模型训练时真正吃到的输入。
//
// 分片每帧布局 = range(262144) | label(65536) | passage(65536)
// 用法：node check-passage.mjs [分片目录] [帧数] [输出目录]
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { join, basename } from "node:path";
import { encodePassage, decodeRangeImage, LIDAR_COMMON } from "../../_audit/jev/src/sensors.js";

const dir = process.argv[2] || "data/v4/te-9401-city";
const nFrames = +(process.argv[3] || 8);
const outDir = process.argv[4] || "_smoke/passage-ref";
const N = 256, NCH = 128, AZ = 1024;
const RANGE_BYTES = NCH * AZ * 2, LABEL_OFF = RANGE_BYTES, PAS_OFF = RANGE_BYTES + N * N;

const idx = JSON.parse(readFileSync(join(dir, "index.json"), "utf8"));
const buf = readFileSync(join(dir, "frames.bin"));
mkdirSync(outDir, { recursive: true });
const n = Math.min(nFrames, idx.frames.length);
console.log(`分片 ${basename(dir)}  帧数 ${n}  -> ${outDir}`);
console.log(`LIDAR_COMMON range=${LIDAR_COMMON.range} mountAhead=${LIDAR_COMMON.mountAhead} channels=${NCH} az=${AZ}`);

const pool = [];
for (let f = 0; f < n; f++) {
  const m = idx.frames[f];
  const rb = buf.subarray(m.off, m.off + RANGE_BYTES);
  const img = new Uint16Array(rb.buffer.slice(rb.byteOffset, rb.byteOffset + rb.byteLength));
  const t0 = Date.now();
  const ref = encodePassage(decodeRangeImage(img, []));            // ← 真 JS 的通过图
  const ms = Date.now() - t0;
  const recorded = buf.subarray(m.off + PAS_OFF, m.off + PAS_OFF + N * N);   // 落盘的那份
  let diff = 0, maxd = 0;
  for (let i = 0; i < N * N; i++) { const d = Math.abs(ref[i] - recorded[i]); if (d) { diff++; if (d > maxd) maxd = d; } }
  writeFileSync(join(outDir, `pass-${String(f).padStart(3, "0")}.bin`), Buffer.from(ref));
  writeFileSync(join(outDir, `rec-${String(f).padStart(3, "0")}.bin`), Buffer.from(recorded));
  pool.push({ frame: f, off: m.off, jsMs: ms, sum: ref.reduce((a, b) => a + b, 0) });
  console.log(`  帧${f} off=${m.off} encodePassage ${ms} ms | JS sum=${pool[pool.length - 1].sum}` +
              ` | 与落盘差异格 ${diff} 最大差 ${maxd}`);
}
writeFileSync(join(outDir, "index.json"), JSON.stringify({ dir, n, frames: pool, lidar: idx.lidar,
  range: LIDAR_COMMON.range, mountAhead: LIDAR_COMMON.mountAhead }, null, 1));
console.log("参考图已写", outDir);
