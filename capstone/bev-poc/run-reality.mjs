// run-reality.mjs — 驱动浏览器端 capture-reality.js 抓 Reality View 训练数据（6 路环视 + 雷达 + 轨道目标视角）。
// 前提：仿真器 vite 在 5173（_audit/jev: npm run dev），接收端 recv-fusion.mjs 在 8766，
// 且接收端的工作目录包含 --out（接收端拒绝写到自身工作目录之外）。
// 用法: node run-reality.mjs --out=reality-v1/tr-7001 --seeds=7001,7002 --types=city,town --frames=300 --mode=traffic
import { chromium } from "file:///D:/brilliant/_audit/jev/node_modules/playwright/index.mjs";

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
  args: ["--enable-unsafe-swiftshader", "--use-angle=default", "--enable-gpu"],
});
const page = await browser.newPage({ viewport: { width: 900, height: 600 } });
page.on("pageerror", (e) => console.log("[pageerror]", String(e).slice(0, 300)));
page.on("console", (m) => { const t = m.text(); if (/错误|error|Error|失败/.test(t)) console.log("[console]", t.slice(0, 200)); });
await page.goto("http://localhost:5173/capture.html", { waitUntil: "load", timeout: 60000 });
await page.waitForFunction(() => window.__ready === true, null, { timeout: 60000 });
console.log("capture.html 就绪，参数:", JSON.stringify(OPTS));
const t0 = Date.now();
// --clips：片段模式（训练数据唯一来源，真车日志格式，配 recv-clip.mjs）；否则旧的随机位姿模式（配 recv-fusion.mjs）
// 裸开关（--clips）解析成 ["clips", undefined]，值是 undefined，只能用 in 判断
OPTS.clips = "clips" in args;
OPTS.audit = "audit" in args;
OPTS.clipSec = +(args.clipSec || 15);
const res = await page.evaluate(async (opts) => {
  const m = await import("/src/capture-reality.js");
  const logs = [];
  const log = (s) => { logs.push(s); window.__capLog = logs; };
  const r = opts.clips ? await m.captureClips({ ...opts, log }) : await m.captureReality({ ...opts, log });
  return { ...r, logs };
}, OPTS);
console.log(JSON.stringify({ ...res, wallSec: +((Date.now() - t0) / 1000).toFixed(1) }, null, 1));
await browser.close();
