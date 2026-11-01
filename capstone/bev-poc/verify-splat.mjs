import { spawn } from "node:child_process";
import { writeFileSync } from "node:fs";
const CHROME = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const PORT = 9468;
const chrome = spawn(CHROME, ["--headless=new","--enable-unsafe-swiftshader","--hide-scrollbars",
  `--remote-debugging-port=${PORT}`,"--window-size=1440,900","--force-device-scale-factor=1",
  "--user-data-dir=D:\\brilliant\\_scratch\\chrome-profile44","--no-first-run","--no-default-browser-check","about:blank"], { stdio: "ignore" });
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
await send("Page.enable"); await send("Runtime.enable");
await send("Page.navigate", { url: "http://localhost:5173/?seed=42&world=city" });
for (let i = 0; i < 90; i++) { await sleep(1000); if ((await ev(`(()=>{const l=document.querySelector('#scene-loader');return l?String(l.hidden):'no'})()`)) === "true") break; }
await sleep(5000);
for (const px of [1, 2, 3]) {
  await ev(`window.__sensorPanels.setLidarSplat(${px})`);
  await sleep(1500);
  const s = JSON.parse(await ev(`JSON.stringify(window.__sensorPanels.stats().lidar)`));
  console.log(`splatPx=${px}: 写入 ${s.painted}  唯一像素 ${s.unique} (${(100*s.camCoverage).toFixed(1)}%)  画面内回波 ${s.inFrame}  z遮挡 ${s.zRejected}  ${px===1 ? ((Math.abs(s.painted+s.zRejected-s.inFrame)<=20) ? '✓ 不变量：写入+z遮挡 ≈ 画面内回波（每回波占 1 像素）' : '✗ 不变量不成立') : ''}`);
  if (px === 1) {
    const cr = JSON.parse(await ev(`(()=>{const c=document.querySelectorAll('#sensor-panels canvas')[3];const r=c.getBoundingClientRect();return JSON.stringify({x:r.x,y:r.y,width:r.width,height:r.height,scale:5})})()`));
    const sc = await send("Page.captureScreenshot", { format: "png", clip: cr });
    writeFileSync("out/panel-lidar-1px-5x.png", Buffer.from(sc.result.data, "base64"));
    console.log("  特写(5x): out/panel-lidar-1px-5x.png", (Buffer.from(sc.result.data,"base64").length/1024).toFixed(0), "KB");
  }
}
await ev(`window.__sensorPanels.setLidarSplat(1)`);
ws.close(); chrome.kill(); process.exit(0);