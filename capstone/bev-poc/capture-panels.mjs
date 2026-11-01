import { spawn } from "node:child_process";
import { writeFileSync } from "node:fs";
const CHROME = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const PORT = 9464;
const chrome = spawn(CHROME, ["--headless=new","--enable-unsafe-swiftshader","--hide-scrollbars",
  `--remote-debugging-port=${PORT}`,"--window-size=1440,900","--force-device-scale-factor=1",
  "--user-data-dir=D:\\brilliant\\_scratch\\chrome-profile42","--no-first-run","--no-default-browser-check","about:blank"], { stdio: "ignore" });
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
const clip = async (idx, name) => {
  const cr = JSON.parse(await ev(`(()=>{const c=document.querySelectorAll('#sensor-panels canvas')[${idx}];const r=c.getBoundingClientRect();return JSON.stringify({x:r.x,y:r.y,width:r.width,height:r.height,scale:4})})()`));
  const s = await send("Page.captureScreenshot", { format: "png", clip: cr });
  writeFileSync(name, Buffer.from(s.result.data, "base64"));
  return (Buffer.from(s.result.data,"base64").length/1024).toFixed(0);
};
await send("Page.enable"); await send("Runtime.enable");
await send("Page.navigate", { url: "http://localhost:5173/?seed=42&world=city" });
for (let i = 0; i < 90; i++) { await sleep(1000); if ((await ev(`(()=>{const l=document.querySelector('#scene-loader');return l?String(l.hidden):'no'})()`)) === "true") break; }
await sleep(5000);
await ev(`window.__sensorPanels.setLidarYawErr(0)`);
await sleep(1500);
console.log("cam 4x:", await clip(2, "out/panel-cam-4x.png"), "KB");
console.log("lidar 4x (0°):", await clip(3, "out/panel-lidar-4x.png"), "KB");
console.log("一致性:", await ev(`JSON.stringify(window.__sensorPanels.edgeConsistency())`));
await ev(`window.__sensorPanels.setLidarYawErr(2)`);
await sleep(2000);
console.log("lidar 4x (注入 2° 偏差):", await clip(3, "out/panel-lidar-yaw2-4x.png"), "KB");
console.log("一致性(2°):", await ev(`JSON.stringify(window.__sensorPanels.edgeConsistency())`));
await ev(`window.__sensorPanels.setLidarYawErr(0)`);
ws.close(); chrome.kill(); process.exit(0);