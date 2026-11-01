import { spawn } from "node:child_process";
import { writeFileSync } from "node:fs";
const CHROME = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const PORT = 9466;
const chrome = spawn(CHROME, ["--headless=new","--enable-unsafe-swiftshader","--hide-scrollbars",
  `--remote-debugging-port=${PORT}`,"--window-size=1440,900","--force-device-scale-factor=1",
  "--user-data-dir=D:\\brilliant\\_scratch\\chrome-profile43","--no-first-run","--no-default-browser-check","about:blank"], { stdio: "ignore" });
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
  if (r.result?.exceptionDetails) return "EXC: " + (r.result.exceptionDetails.exception?.description||"").slice(0,300);
  return r.result?.result?.value; };
const clip = async (idx, name, scale) => {
  const cr = JSON.parse(await ev(`(()=>{const c=document.querySelectorAll('#sensor-panels canvas')[${idx}];const r=c.getBoundingClientRect();return JSON.stringify({x:r.x,y:r.y,width:r.width,height:r.height,scale:${scale||4}})})()`));
  const s = await send("Page.captureScreenshot", { format: "png", clip: cr });
  writeFileSync(name, Buffer.from(s.result.data, "base64"));
  return (Buffer.from(s.result.data,"base64").length/1024).toFixed(0);
};
const analyze = `(() => {
  const c = document.querySelectorAll('#sensor-panels canvas')[3];
  const d = c.getContext('2d').getImageData(0,0,c.width,c.height).data;
  let painted = 0, greenDom = 0, redSide = 0, blueSide = 0, neutral = 0, bg = 0;
  const bad = [];
  for (let k = 0; k < d.length; k += 4) {
    const r = d[k], g = d[k+1], b = d[k+2];
    if (r === 11 && g === 16 && b === 32) { bg++; continue; }
    painted++;
    if (g > r + 8 && g > b + 8) { greenDom++; if (bad.length < 3) bad.push([r,g,b]); }
    else if (r > b + 8) redSide++;
    else if (b > r + 8) blueSide++;
    else neutral++;
  }
  return JSON.stringify({ painted, backgroundSlate: bg, greenDominant: greenDom, greenExamples: bad,
    redSide, blueSide, neutral,
    greenPct: +(100*greenDom/Math.max(1,painted)).toFixed(2) });
})()`;
await send("Page.enable"); await send("Runtime.enable");
await send("Page.navigate", { url: "http://localhost:5173/?seed=42&world=city" });
for (let i = 0; i < 90; i++) { await sleep(1000); if ((await ev(`(()=>{const l=document.querySelector('#scene-loader');return l?String(l.hidden):'no'})()`)) === "true") break; }
await sleep(5000);
console.log("=== 模式 lum（默认：相机像素亮度 → 红蓝）===");
console.log("  stats:", await ev(`JSON.stringify(window.__sensorPanels.stats().lidar)`));
console.log("  色相分布:", await ev(analyze));
console.log("  特写:", await clip(3, "out/panel-lidar-rdbu-4x.png"), "KB");
await ev(`window.__sensorPanels.setLidarColorMode("depth")`);
await sleep(1200);
console.log("\n=== 模式 depth（距离 → 红蓝，近红远蓝）===");
console.log("  色相分布:", await ev(analyze));
console.log("  特写:", await clip(3, "out/panel-lidar-rdbu-depth-4x.png"), "KB");
await ev(`window.__sensorPanels.setLidarColorMode("camera")`);
await sleep(1200);
console.log("\n=== 阳性对照 模式 camera（相机原色，应当能测出绿色像素）===");
console.log("  色相分布:", await ev(analyze));
await ev(`window.__sensorPanels.setLidarColorMode("lum")`);
await sleep(800);
console.log("\n一致性仪器:", await ev(`JSON.stringify(window.__sensorPanels.edgeConsistency())`));
console.log("异常:", logs.length ? logs.slice(0,3).join(" | ") : "无");
ws.close(); chrome.kill(); process.exit(0);