import { spawn } from "node:child_process";
import { writeFileSync } from "node:fs";
const CHROME = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const PORT = 9474;
const chrome = spawn(CHROME, ["--headless=new","--enable-unsafe-swiftshader","--hide-scrollbars",
  `--remote-debugging-port=${PORT}`,"--window-size=1440,900","--force-device-scale-factor=1",
  "--user-data-dir=D:\\brilliant\\_scratch\\chrome-profile47","--no-first-run","--no-default-browser-check","about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let t = null;
for (let i = 0; i < 60; i++) { try { const l = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json(); t = l.find((x) => x.type === "page"); if (t) break; } catch {} await sleep(500); }
const ws = new WebSocket(t.webSocketDebuggerUrl);
let id = 0; const pend = new Map(); const logs = [];
ws.addEventListener("message", (e) => { const m = JSON.parse(e.data);
  if (m.id && pend.has(m.id)) { pend.get(m.id)(m); pend.delete(m.id); return; }
  if (m.method === "Runtime.exceptionThrown") logs.push("[异常] " + (m.params.exceptionDetails?.exception?.description||"").slice(0,200)); });
await new Promise((r) => ws.addEventListener("open", r));
const send = (mm, p = {}) => { const i = ++id; ws.send(JSON.stringify({ id: i, method: mm, params: p })); return new Promise((r) => pend.set(i, r)); };
const ev = async (e, ap = false) => { const r = await send("Runtime.evaluate", { expression: e, returnByValue: true, awaitPromise: ap });
  if (r.result?.exceptionDetails) return "EXC: " + (r.result.exceptionDetails.exception?.description||"").slice(0,250);
  return r.result?.result?.value; };
await send("Page.enable"); await send("Runtime.enable");
await send("Page.navigate", { url: "http://localhost:5173/?seed=42&world=city" });
for (let i = 0; i < 90; i++) { await sleep(1000); if ((await ev(`(()=>{const l=document.querySelector('#scene-loader');return l?String(l.hidden):'no'})()`)) === "true") break; }
await sleep(6000);
console.log("默认色模:", await ev(`JSON.stringify(window.__sensorPanels.stats().lidar.colorMode)`));
const aud = JSON.parse(await ev(`JSON.stringify(window.__sensorPanels.lidarDepthAudit(6, 60))`));
console.log("\n=== 距离-颜色审计（按回波距离分箱，统计面板对应像素的平均 RGB）===");
console.log("  距离区间      像素数   平均距离   平均RGB            蓝-红");
for (const b of aud.bins) {
  console.log(`  ${b.range.padEnd(12)} ${String(b.n).padStart(6)}   ${String(b.meanDist).padStart(6)}m   (${String(b.rgb[0]).padStart(3)},${String(b.rgb[1]).padStart(3)},${String(b.rgb[2]).padStart(3)})   ${String(b.blueMinusRed).padStart(5)}`);
}
console.log(`\n  蓝-红 随距离单调不减: ${aud.monotonicBlueMinusRed ? "是 ✓（颜色确实编码了距离）" : "否 ✗"}`);
console.log("\n异常:", logs.length ? logs.slice(0,3).join(" | ") : "无");
const cr = JSON.parse(await ev(`(()=>{const c=document.querySelectorAll('#sensor-panels canvas')[3];const r=c.getBoundingClientRect();return JSON.stringify({x:r.x,y:r.y,width:r.width,height:r.height,scale:4})})()`));
const s = await send("Page.captureScreenshot", { format: "png", clip: cr });
writeFileSync("out/panel-lidar-depthcolored-4x.png", Buffer.from(s.result.data, "base64"));
console.log("特写(4x): out/panel-lidar-depthcolored-4x.png", (Buffer.from(s.result.data,"base64").length/1024).toFixed(0), "KB");
ws.close(); chrome.kill(); process.exit(0);