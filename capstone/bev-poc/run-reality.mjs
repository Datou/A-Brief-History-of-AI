// run-reality.mjs — 驱动浏览器端 capture-reality.js 抓 Reality View 训练数据（6 路环视 + 雷达 + 轨道目标视角）。
// 前提：仿真器 vite 在 5173（_audit/jev: npm run dev），接收端 recv-fusion.mjs 在 8766，
// 且接收端的工作目录包含 --out（接收端拒绝写到自身工作目录之外）。
// 用法: node run-reality.mjs --out=reality-v1/tr-7001 --seeds=7001,7002 --types=city,town --frames=300 --mode=traffic
import { chromium } from "file:///D:/brilliant/_audit/jev/node_modules/playwright/index.mjs";
import { readFileSync } from "node:fs";

const args = Object.fromEntries(process.argv.slice(2).map((a) => a.replace(/^--/, "").split("=")));
const OPTS = {
  out: args.out || "reality-v1/smoke",
  seeds: (args.seeds || "7001").split(",").map(Number),
  types: (args.types || "city,town").split(","),
  frames: +(args.frames || 100),
  mode: args.mode || "traffic",
  step: +(args.step || 26),
  start: +(args.start || 40),
  targets: +(args.targets || 4),
  recv: args.recv || "http://127.0.0.1:8766",
};

const CHROME = "C:/Program Files/Google/Chrome/Application/chrome.exe";
const browser = await chromium.launch({
  executablePath: CHROME, headless: true,
  args: ["--enable-unsafe-swiftshader", `--use-angle=${args.angle || 'default'}`, "--enable-gpu"],
});
const page = await browser.newPage({ viewport: { width: 900, height: 600 } });
page.on("pageerror", (e) => console.log("[pageerror]", String(e).slice(0, 300)));
page.on("console", (m) => { const t = m.text(); if (/错误|error|Error|失败/.test(t)) console.log("[console]", t.slice(0, 200)); });
await page.goto("http://localhost:5173/capture.html", { waitUntil: "load", timeout: 60000 });
await page.waitForFunction(() => window.__ready === true, null, { timeout: 60000 });
const t0 = Date.now();
// --clips：片段模式（训练数据唯一来源，真车日志格式，配 recv-clip.mjs）；否则旧的随机位姿模式（配 recv-fusion.mjs）
// 裸开关（--clips）解析成 ["clips", undefined]，值是 undefined，只能用 in 判断
OPTS.clips = "clips" in args;
OPTS.audit = "audit" in args;
OPTS.clipSec = +(args.clipSec || 15);
OPTS.coverage = "coverage" in args;
OPTS.controlledTraffic = "controlled" in args;
OPTS.scenario = args.scenario || "natural";
OPTS.passDirection = +(args.passDirection || 1);
if (args.coveragePlan) OPTS.coverageTargets = JSON.parse(readFileSync(args.coveragePlan, "utf8"));
for (const key of ["rseed", "vmaxCity", "vmaxHighway", "hz"]) {
  if (key in args) OPTS[key] = +args[key];
}
// GT 验收视角（只有带 --gt 才渲染，且只写进 _gt/，不进训练）
// 视角集合 = 8 方位 x 4 仰角 x 3 距离 = 96 个，覆盖 Reality View 的拖动范围（az 0 = 车后）。
if ("gt" in args) {
  OPTS.gtFrames = (args.gtFrames ? String(args.gtFrames).split(",").map(Number) : [44]);
  const views = [];
  for (const az of [0, 45, 90, 135, 180, 225, 270, 315]) {
    for (const el of [10, 25, 45, 65]) {
      for (const dist of [8, 16, 25]) {
        views.push({ az, el, dist, lookAhead: 6, lookH: 0.7, fov: 60 });
      }
    }
  }
  views.push({ az: 0, el: 25, dist: 10, lookAhead: 12, lookH: 0.7, fov: 65, tag: "product" });
  OPTS.gtViews = views;
}
console.log("capture.html 就绪，参数:", JSON.stringify(OPTS));
const res = await page.evaluate(async (opts) => {
  const m = await import("/src/capture-reality.js");
  const logs = [];
  const log = (s) => { logs.push(s); window.__capLog = logs; };
  const r = opts.clips ? await m.captureClips({ ...opts, log }) : await m.captureReality({ ...opts, log });
  return { ...r, logs };
}, OPTS);
console.log(JSON.stringify({ ...res, wallSec: +((Date.now() - t0) / 1000).toFixed(1) }, null, 1));
await browser.close();
