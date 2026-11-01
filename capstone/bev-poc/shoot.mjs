// shoot.mjs — 用 CDP 驱动无头 Chrome：等页面真正就绪再截图，并收集控制台错误
// 用法: node shoot.mjs <url> <输出png> [等待秒数]
import { spawn } from "node:child_process";
import { writeFileSync, mkdirSync } from "node:fs";

const url = process.argv[2] || "http://localhost:5173/?seed=42&world=city";
const outPath = process.argv[3] || "out/shot.png";
const maxWait = Number(process.argv[4] || 90);
const clickSel = process.argv[5] || null;
const CHROME = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const PORT = 9333;

const chrome = spawn(CHROME, [
  "--headless=new", "--enable-unsafe-swiftshader", "--hide-scrollbars",
  `--remote-debugging-port=${PORT}`, "--window-size=1440,900", "--force-device-scale-factor=1",
  `--user-data-dir=D:\\brilliant\\_scratch\\chrome-profile2`,
  "--no-first-run", "--no-default-browser-check", "--disable-extensions",
  "about:blank",
], { stdio: "ignore" });

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function getJson(path) {
  const r = await fetch(`http://127.0.0.1:${PORT}${path}`);
  return r.json();
}

let target = null;
for (let i = 0; i < 60; i++) {
  try {
    const list = await getJson("/json/list");
    target = list.find((t) => t.type === "page");
    if (target) break;
  } catch {}
  await sleep(500);
}
if (!target) { console.log("CHROME 未就绪"); chrome.kill(); process.exit(1); }
console.log("CDP 目标:", target.id);

const ws = new WebSocket(target.webSocketDebuggerUrl);
let msgId = 0;
const pending = new Map();
const logs = [];
ws.addEventListener("message", (ev) => {
  const msg = JSON.parse(ev.data);
  if (msg.id && pending.has(msg.id)) { pending.get(msg.id)(msg); pending.delete(msg.id); return; }
  if (msg.method === "Runtime.consoleAPICalled") {
    logs.push(`[console.${msg.params.type}] ` + msg.params.args.map((a) => a.value ?? a.description ?? a.type).join(" "));
  } else if (msg.method === "Runtime.exceptionThrown") {
    logs.push("[exception] " + (msg.params.exceptionDetails?.exception?.description || msg.params.exceptionDetails?.text));
  } else if (msg.method === "Log.entryAdded") {
    logs.push(`[log.${msg.params.entry.level}] ${msg.params.entry.text}`.slice(0, 300));
  }
});
await new Promise((r) => ws.addEventListener("open", r));
function send(method, params = {}) {
  const id = ++msgId;
  ws.send(JSON.stringify({ id, method, params }));
  return new Promise((r) => pending.set(id, r));
}

await send("Runtime.enable");
await send("Log.enable");
await send("Page.enable");
console.log("导航到", url);
await send("Page.navigate", { url });

const probeExpr = `(() => {
  const c = document.querySelector('canvas');
  return JSON.stringify({
    readyState: document.readyState,
    loaderHidden: (() => { const l = document.querySelector("#scene-loader"); return l ? l.hidden : null; })(),
    speedText: (() => { const s = document.querySelector("#speed"); return s ? s.textContent : null; })(),
    canvases: document.querySelectorAll('canvas').length,
    canvasSize: c ? c.width + 'x' + c.height : null,
    bodyClass: document.body ? document.body.className : null,
    text: document.body ? document.body.innerText.replace(/\\s+/g, ' ').slice(0, 180) : null,
  });
})()`;

let last = null;
const t0 = Date.now();
for (let i = 0; i < maxWait; i++) {
  await sleep(1000);
  const r = await send("Runtime.evaluate", { expression: probeExpr, returnByValue: true });
  const v = r.result?.result?.value;
  if (v !== last) { console.log(`  t+${i + 1}s ${v}`); last = v; }
  let parsed = null;
  try { parsed = JSON.parse(v); } catch {}
  // 就绪判据：canvas 存在且尺寸非 0，且页面上没有 "LOADING" 文案
  if (parsed && parsed.loaderHidden === true) {
    console.log(`  判定就绪（用时 ${Date.now() - t0} ms）`);
    break;
  }
}
if (clickSel) {
  const r = await send("Runtime.evaluate", { expression: `(() => { const el = document.querySelector(${JSON.stringify(clickSel)}); if (!el) return "NOT FOUND"; el.click(); return "CLICKED " + el.id; })()`, returnByValue: true });
  console.log("  点击 " + clickSel + " -> " + r.result?.result?.value);
  await sleep(5000);
}
await sleep(3000);   // 让渲染稳定几帧

const shot = await send("Page.captureScreenshot", { format: "png" });
if (!shot.result?.data) { console.log("截图失败", JSON.stringify(shot).slice(0, 300)); }
else {
  mkdirSync("out", { recursive: true });
  writeFileSync(outPath, Buffer.from(shot.result.data, "base64"));
  console.log("已写入", outPath, shot.result.data.length, "base64 字符");
}

console.log("\n=== 浏览器日志（最近 30 条）===");
for (const l of logs.slice(-30)) console.log("  " + l);
if (!logs.length) console.log("  （无）");

ws.close();
chrome.kill();
process.exit(0);