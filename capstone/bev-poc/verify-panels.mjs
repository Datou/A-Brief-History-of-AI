import { spawn } from "node:child_process";
import { writeFileSync } from "node:fs";
const CHROME = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const PORT = 9366;
const chrome = spawn(CHROME, ["--headless=new","--enable-unsafe-swiftshader","--hide-scrollbars",
  `--remote-debugging-port=${PORT}`,"--window-size=1440,900","--force-device-scale-factor=1",
  "--user-data-dir=D:\\brilliant\\_scratch\\chrome-profile5","--no-first-run","--no-default-browser-check","about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let t = null;
for (let i = 0; i < 60; i++) { try { const l = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json(); t = l.find((x) => x.type === "page"); if (t) break; } catch {} await sleep(500); }
if (!t) { console.log("chrome 未就绪"); chrome.kill(); process.exit(1); }
const ws = new WebSocket(t.webSocketDebuggerUrl);
let id = 0; const pend = new Map(); const logs = [];
ws.addEventListener("message", (ev) => { const m = JSON.parse(ev.data);
  if (m.id && pend.has(m.id)) { pend.get(m.id)(m); pend.delete(m.id); return; }
  if (m.method === "Runtime.consoleAPICalled") logs.push("[" + m.params.type + "] " + m.params.args.map((a) => a.value ?? a.description ?? a.type).join(" "));
  if (m.method === "Runtime.exceptionThrown") logs.push("[异常] " + (m.params.exceptionDetails?.exception?.description || "").slice(0, 200));
});
await new Promise((r) => ws.addEventListener("open", r));
const send = (mm, p = {}) => { const i = ++id; ws.send(JSON.stringify({ id: i, method: mm, params: p })); return new Promise((r) => pend.set(i, r)); };
const ev = async (e, ap = false) => (await send("Runtime.evaluate", { expression: e, returnByValue: true, awaitPromise: ap })).result?.result?.value;
await send("Page.enable"); await send("Runtime.enable"); await send("Log.enable");
await send("Page.navigate", { url: "http://localhost:5173/?seed=42&world=city" });
for (let i = 0; i < 90; i++) { await sleep(1000); if ((await ev(`(()=>{const l=document.querySelector('#scene-loader');return l?String(l.hidden):'no'})()`)) === "true") { console.log(`场景加载完成 ${i + 1}s`); break; } }
await sleep(4000);
const info = await ev(`(()=>{ const w=document.getElementById('sensor-panels');
  const s = window.__sensorPanels ? window.__sensorPanels.stats() : null;
  return JSON.stringify({ panels: w?w.children.length:0, rect: w?JSON.stringify(w.getBoundingClientRect()):null, stats: s }); })()`);
console.log("面板状态:", info);
await sleep(3000);
console.log("3 秒后再看帧计数:", await ev(`JSON.stringify(window.__sensorPanels ? window.__sensorPanels.stats() : null)`));
const shot = await send("Page.captureScreenshot", { format: "png" });
writeFileSync("out/live-panels.png", Buffer.from(shot.result.data, "base64"));
console.log("截图: out/live-panels.png", (Buffer.from(shot.result.data,"base64").length/1024).toFixed(0), "KB");
console.log("\n浏览器日志（最近 12 条）:");
for (const l of logs.slice(-12)) console.log("  " + l);
ws.close(); chrome.kill(); process.exit(0);