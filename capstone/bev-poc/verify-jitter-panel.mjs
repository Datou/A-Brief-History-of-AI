import { spawn } from "node:child_process";
import { writeFileSync } from "node:fs";
const CHROME = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const PORT = 9470;
const chrome = spawn(CHROME, ["--headless=new","--enable-unsafe-swiftshader","--hide-scrollbars",
  `--remote-debugging-port=${PORT}`,"--window-size=1440,900","--force-device-scale-factor=1",
  "--user-data-dir=D:\\brilliant\\_scratch\\chrome-profile45","--no-first-run","--no-default-browser-check","about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let t = null;
for (let i = 0; i < 60; i++) { try { const l = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json(); t = l.find((x) => x.type === "page"); if (t) break; } catch {} await sleep(500); }
const ws = new WebSocket(t.webSocketDebuggerUrl);
let id = 0; const pend = new Map();
ws.addEventListener("message", (e) => { const m = JSON.parse(e.data); if (m.id && pend.has(m.id)) { pend.get(m.id)(m); pend.delete(m.id); } });
await new Promise((r) => ws.addEventListener("open", r));
const send = (mm, p = {}) => { const i = ++id; ws.send(JSON.stringify({ id: i, method: mm, params: p })); return new Promise((r) => pend.set(i, r)); };
const ev = async (e, ap = false) => { const r = await send("Runtime.evaluate", { expression: e, returnByValue: true, awaitPromise: ap });
  if (r.result?.exceptionDetails) return "EXC: " + (r.result.exceptionDetails.exception?.description||"").slice(0,250);
  return r.result?.result?.value; };
const clip = async (idx, name, scale) => {
  const cr = JSON.parse(await ev(`(()=>{const c=document.querySelectorAll('#sensor-panels canvas')[${idx}];const r=c.getBoundingClientRect();return JSON.stringify({x:r.x,y:r.y,width:r.width,height:r.height,scale:${scale||4}})})()`));
  const s = await send("Page.captureScreenshot", { format: "png", clip: cr });
  writeFileSync(name, Buffer.from(s.result.data, "base64"));
  return (Buffer.from(s.result.data,"base64").length/1024).toFixed(0);
};
await send("Page.enable"); await send("Runtime.enable");
await send("Page.navigate", { url: "http://localhost:5173/?seed=42&world=city" });
for (let i = 0; i < 90; i++) { await sleep(1000); if ((await ev(`(()=>{const l=document.querySelector('#scene-loader');return l?String(l.hidden):'no'})()`)) === "true") break; }
await sleep(6000);
const show = async (label) => {
  const s = JSON.parse(await ev(`JSON.stringify(window.__sensorPanels.stats().lidar)`));
  const e = JSON.parse(await ev(`JSON.stringify(window.__sensorPanels.edgeConsistency())`));
  console.log(`${label.padEnd(26)} 点数 ${s.painted} 覆盖 ${(100*s.camCoverage).toFixed(1)}% | 跨模态比值 ${e.ratio} (边缘组 ${e.edgeGrad} / 平坦组 ${e.flatGrad})`);
};
await ev(`window.__sensorPanels.setLidarNoise(false); window.__sensorPanels.setLidarSpeed(0)`);
await sleep(2500); await show("理想（静止、无噪声）");
await ev(`window.__sensorPanels.setLidarNoise(true)`);
await sleep(2500); await show("开噪声");
console.log("  噪声特写:", await clip(3, "out/panel-lidar-noise-4x.png"), "KB");
await ev(`window.__sensorPanels.setLidarNoise(false); window.__sensorPanels.setLidarSpeed(12)`);
await sleep(2500); await show("假装 12 m/s（扫描剪切）");
console.log("  剪切特写:", await clip(3, "out/panel-lidar-sweep12-4x.png"), "KB");
await ev(`window.__sensorPanels.setLidarSpeed(0)`);
await sleep(1500);
ws.close(); chrome.kill(); process.exit(0);