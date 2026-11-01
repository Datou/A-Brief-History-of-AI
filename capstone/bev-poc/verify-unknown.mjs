import { spawn } from "node:child_process";
import { writeFileSync } from "node:fs";
const CHROME = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const PORT = 9476;
const chrome = spawn(CHROME, ["--headless=new","--enable-unsafe-swiftshader","--hide-scrollbars",
  `--remote-debugging-port=${PORT}`,"--window-size=1440,900","--force-device-scale-factor=1",
  "--user-data-dir=D:\\brilliant\\_scratch\\chrome-profile48","--no-first-run","--no-default-browser-check","about:blank"], { stdio: "ignore" });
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
await sleep(9000);
console.log("语义图就绪:", await ev(`JSON.stringify(window.__sensorPanels.stats().sem)`));
const stat = `(() => {
  const c = document.querySelectorAll('#sensor-panels canvas')[1];
  const W = c.width, H = c.height;
  const d = c.getContext('2d').getImageData(0,0,W,H).data;
  let dark = 0, orange = 0, blue = 0, green = 0, light = 0, other = 0;
  for (let k = 0; k < d.length; k += 4) {
    const r = d[k], g = d[k+1], b = d[k+2];
    if (r < 70 && g < 80 && b < 110) dark++;
    else if (r > 180 && g > 80 && g < 170 && b < 120) orange++;
    else if (b > 120 && b > r + 30) blue++;
    else if (g > 110 && g > r + 20 && g > b + 20) green++;
    else if (r > 190 && g > 190 && b > 190) light++;
    else other++;
  }
  const n = W*H;
  return JSON.stringify({ darkUnknown: dark, darkPct: +(100*dark/n).toFixed(1), freeLight: light, vehicleOrange: orange,
    structureBlue: blue, vegGreen: green, other, total: n });
})()`;
console.log("BEV 面板色类分布:", await ev(stat));
await ev(`window.__sensorPanels.setBevShowUnknown(false)`);
await sleep(1200);
const off = JSON.parse(await ev(stat));
console.log("关掉无证据区渲染后: 深色 " + off.darkPct + "% （对照，应当显著下降）");
await ev(`window.__sensorPanels.setBevShowUnknown(true)`);
await sleep(1500);
const cr = JSON.parse(await ev(`(()=>{const c=document.querySelectorAll('#sensor-panels canvas')[1];const r=c.getBoundingClientRect();return JSON.stringify({x:r.x,y:r.y,width:r.width,height:r.height,scale:3})})()`));
const s = await send("Page.captureScreenshot", { format: "png", clip: cr });
writeFileSync("out/panel-bev-unknown.png", Buffer.from(s.result.data, "base64"));
console.log("BEV 特写: out/panel-bev-unknown.png", (Buffer.from(s.result.data,"base64").length/1024).toFixed(0), "KB");
console.log("异常:", logs.length ? logs.slice(0,3).join(" | ") : "无");
ws.close(); chrome.kill(); process.exit(0);