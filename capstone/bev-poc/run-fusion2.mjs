// run-fusion2.mjs — 驱动浏览器端 capture-fusion.js 抓"相机+雷达同 tick"数据。
// 用法: node run-fusion2.mjs --out=data/fusion2/s --seeds=7001,7002 --types=city,town --frames=120 --mode=traffic
import { chromium } from "file:///D:/brilliant/_audit/jev/node_modules/playwright/index.mjs";

const args = Object.fromEntries(process.argv.slice(2).map((a) => a.replace(/^--/, "").split("=")));
const OPTS = {
  out: args.out || "data/fusion2/s",
  seeds: (args.seeds || "9001,9002").split(",").map(Number),
  types: (args.types || "city,town").split(","),
  frames: +(args.frames || 120),
  mode: args.mode || "traffic",
  step: +(args.step || 26),
  start: +(args.start || 40),
  imgW: +(args.imgW || 512), imgH: +(args.imgH || 288),
  recv: args.recv || "http://127.0.0.1:8766",
  source: args.source || "gpu",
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
const res = await page.evaluate(async (opts) => {
  const m = await import("/src/capture-fusion.js");
  const logs = [];
  const r = await m.captureFusion({ ...opts, log: (s) => { logs.push(s); window.__capLog = logs; } });
  return { ...r, logs };
}, OPTS);
console.log(JSON.stringify({ ...res, wallSec: +((Date.now() - t0) / 1000).toFixed(1) }, null, 1));
await browser.close();