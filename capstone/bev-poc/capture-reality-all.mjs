// capture-reality-all.mjs — 按划分表批量抓 Reality View 片段日志（clip 模式），可断点续跑。
// 每个 worker 连一个 recv-clip.mjs 接收端（端口 8766+i，接收端一次只写一个片段），worker 之间按 seed 交错。
// 用法: node capture-reality-all.mjs --root=E:/reality-data --workers=2 [--only=tr,te]
import { spawn, spawnSync } from "node:child_process";
import { existsSync, appendFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname } from "node:path";

const args = Object.fromEntries(process.argv.slice(2).map((a) => a.replace(/^--/, "").split("=")));
const ROOT = args.root || "E:/reality-data";
const WORKERS = +(args.workers || 2);
const WORKER = args.worker != null ? +args.worker : null;
const ONLY = args.only ? args.only.split(",") : null;
const CHUNK = +(args.chunk || 5);
const HERE = dirname(fileURLToPath(import.meta.url));

// 每个 (seed, world) 一个 15 s 片段。seed 区间互不相交；te 是测试片段，带 audit 真值文件（只给自动标注验收）
const SPLITS = [
  { pre: "tr", seeds: [7001, 7140], types: ["city", "town"] },
  { pre: "hw", seeds: [7201, 7220], types: ["highway"] },
  { pre: "te", seeds: [9501, 9514], types: ["city", "town"], audit: true },
  { pre: "th", seeds: [9601, 9604], types: ["highway"], audit: true },
];

const LOG = `${ROOT}/capture-clips.log`;
const log = (s) => { const l = `[${new Date().toISOString()}] ${s}`; console.log(l); appendFileSync(LOG, l + "\n"); };

if (WORKER == null) {
  const kids = [];
  for (let w = 0; w < WORKERS; w++)
    kids.push(new Promise((res) => spawn(process.execPath, [process.argv[1], ...process.argv.slice(2), `--worker=${w}`], { stdio: "inherit" }).on("exit", res)));
  await Promise.all(kids);
  log("全部 worker 结束");
  process.exit(0);
}

const recv = `http://127.0.0.1:${8766 + WORKER}`;
for (const sp of SPLITS) {
  if (ONLY && !ONLY.includes(sp.pre)) continue;
  const todo = [];
  for (let s = sp.seeds[0]; s <= sp.seeds[1]; s++) {
    if (s % WORKERS !== WORKER) continue;
    if (!sp.types.every((t) => existsSync(`${ROOT}/clips-v1/${sp.pre}-${s}-${t}/index.json`))) todo.push(s);
  }
  log(`worker ${WORKER} ${sp.pre}: ${todo.length} 个 seed 待抓`);
  for (let i = 0; i < todo.length; i += CHUNK) {
    const seeds = todo.slice(i, i + CHUNK);
    const argv = ["run-reality.mjs", "--clips", `--out=clips-v1/${sp.pre}`, `--seeds=${seeds.join(",")}`,
      `--types=${sp.types.join(",")}`, `--recv=${recv}`, ...(sp.audit ? ["--audit"] : [])];
    const r = spawnSync(process.execPath, argv, { cwd: HERE, encoding: "utf8", timeout: 60 * 60 * 1000 });
    const out = (r.stdout || "") + (r.stderr || "");
    const m = out.match(/"frames": (\d+),\s*"msPerFrame": ([\d.]+)/);
    if (r.status !== 0 || !m) log(`worker ${WORKER} ${sp.pre} seeds ${seeds[0]}..${seeds.at(-1)} 失败: ${out.slice(-800)}`);
    else log(`worker ${WORKER} ${sp.pre} seeds ${seeds[0]}..${seeds.at(-1)}: ${m[1]} 帧, ${(+m[2]).toFixed(0)} ms/帧`);
  }
}
