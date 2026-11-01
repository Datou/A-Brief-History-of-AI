import { spawn } from "node:child_process";
const CHROME = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const PORT = 9377;
const chrome = spawn(CHROME, ["--headless=new","--enable-unsafe-swiftshader","--hide-scrollbars",
  `--remote-debugging-port=${PORT}`,"--window-size=1440,900","--user-data-dir=D:\\brilliant\\_scratch\\chrome-profile6",
  "--no-first-run","--no-default-browser-check","about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let t = null;
for (let i = 0; i < 60; i++) { try { const l = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json(); t = l.find((x) => x.type === "page"); if (t) break; } catch {} await sleep(500); }
const ws = new WebSocket(t.webSocketDebuggerUrl);
let id = 0; const pend = new Map(); const errs = [];
ws.addEventListener("message", (ev) => { const m = JSON.parse(ev.data);
  if (m.id && pend.has(m.id)) { pend.get(m.id)(m); pend.delete(m.id); return; }
  if (m.method === "Runtime.exceptionThrown") errs.push((m.params.exceptionDetails?.exception?.description||"").slice(0,150)); });
await new Promise((r) => ws.addEventListener("open", r));
const send = (mm, p = {}) => { const i = ++id; ws.send(JSON.stringify({ id: i, method: mm, params: p })); return new Promise((r) => pend.set(i, r)); };
const ev = async (e, ap = false) => (await send("Runtime.evaluate", { expression: e, returnByValue: true, awaitPromise: ap })).result?.result?.value;
await send("Page.enable"); await send("Runtime.enable");
await send("Page.navigate", { url: "http://localhost:5173/?seed=42&world=city" });
for (let i = 0; i < 90; i++) { await sleep(1000); if ((await ev(`(()=>{const l=document.querySelector('#scene-loader');return l?String(l.hidden):'no'})()`)) === "true") break; }
await sleep(3000);
const r = await ev(`(async () => {
  const m = await import('/src/main.js');
  const s = m.scene;
  const mask = (o) => (o && o.layers) ? o.layers.mask : null;
  return JSON.stringify({
    sensorCone: mask(s.sensorCone), destination: mask(s.destination),
    impacts: mask(s.impacts && s.impacts.group), vectors: mask(s.vectors && s.vectors.group),
    mainCamera: mask(s.camera), panels: !!document.getElementById('sensor-panels'),
    stats: window.__sensorPanels ? window.__sensorPanels.stats() : null,
  });
})()`, true);
console.log("层掩码检查:", r);
console.log("期望: 调试对象 mask=2（仅 layer 1），mainCamera mask=3（layer 0+1）");
console.log("异常:", errs.length ? errs : "无");
const shot = await send("Page.captureScreenshot", { format: "png" });
const { writeFileSync } = await import("node:fs");
writeFileSync("out/live-panels.png", Buffer.from(shot.result.data, "base64"));
console.log("截图已更新: out/live-panels.png");
ws.close(); chrome.kill(); process.exit(0);