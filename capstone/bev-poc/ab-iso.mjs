import { spawn } from "node:child_process";
import { writeFileSync } from "node:fs";
import { decodePNG } from "./pngstats.mjs";
const CHROME = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const PORT = 9397;
const chrome = spawn(CHROME, ["--headless=new","--enable-unsafe-swiftshader","--hide-scrollbars",
  `--remote-debugging-port=${PORT}`,"--window-size=1440,900","--force-device-scale-factor=1",
  "--user-data-dir=D:\\brilliant\\_scratch\\chrome-profile21","--no-first-run","--no-default-browser-check","about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let t = null;
for (let i = 0; i < 60; i++) { try { const l = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json(); t = l.find((x) => x.type === "page"); if (t) break; } catch {} await sleep(500); }
const ws = new WebSocket(t.webSocketDebuggerUrl);
let id = 0; const pend = new Map();
ws.addEventListener("message", (e) => { const m = JSON.parse(e.data); if (m.id && pend.has(m.id)) { pend.get(m.id)(m); pend.delete(m.id); } });
await new Promise((r) => ws.addEventListener("open", r));
const send = (mm, p = {}) => { const i = ++id; ws.send(JSON.stringify({ id: i, method: mm, params: p })); return new Promise((r) => pend.set(i, r)); };
const ev = async (e, ap = false) => { const r = await send("Runtime.evaluate", { expression: e, returnByValue: true, awaitPromise: ap });
  if (r.result?.exceptionDetails) return "EXC"; return r.result?.result?.value; };
const shot = async (n) => { const s = await send("Page.captureScreenshot", { format: "png" }); writeFileSync("out/"+n, Buffer.from(s.result.data,"base64")); return "out/"+n; };
function diffStat(p1, p2) {
  const A = decodePNG(p1), B = decodePNG(p2), da = A.data, db = B.data;
  let n=0,minX=1e9,maxX=-1,minY=1e9,maxY=-1;
  for (let y=0;y<800;y++) for (let x=0;x<1414;x++){const k=(y*1414+x)*4;
    if (Math.abs(da[k]-db[k])+Math.abs(da[k+1]-db[k+1])+Math.abs(da[k+2]-db[k+2])>8){n++;if(x<minX)minX=x;if(x>maxX)maxX=x;if(y<minY)minY=y;if(y>maxY)maxY=y;}}
  return { n, bbox: n?[minX,minY,maxX,maxY]:null, size: n?[maxX-minX+1,maxY-minY+1]:null };
}
await send("Page.enable"); await send("Runtime.enable");
await send("Page.navigate", { url: "http://localhost:5173/?seed=42&world=city" });
for (let i = 0; i < 90; i++) { await sleep(1000); if ((await ev(`(()=>{const l=document.querySelector('#scene-loader');return l?String(l.hidden):'no'})()`)) === "true") break; }
await sleep(2500);

// 隔离：只留 .navigation-hud，其他 UI 与世界画布全隐
await ev(`document.getElementById('sensor-panels').style.display='none';
  document.getElementById('world-canvas').style.visibility='hidden';
  for (const s of ['.topbar','.bottom-hud','#hud','.drive-area > *:not(.navigation-hud)']) {
    document.querySelectorAll(s).forEach(e => { if (!e.classList.contains('navigation-hud')) e.style.visibility='hidden'; });
  }`);
await sleep(700);
await ev(`document.querySelector('.navigation-hud').style.display=''`); await sleep(400);
const a = await shot("iso-on.png");
await ev(`document.querySelector('.navigation-hud').style.display='none'`); await sleep(400);
const b = await shot("iso-off.png");
const a2 = await shot("iso-off2.png");
console.log("噪声底 (off vs off2):", JSON.stringify(diffStat(b, a2)));
const d = diffStat(a, b);
console.log("切 HUD 显隐差集:", JSON.stringify(d));
console.log("导航 HUD DOM 矩形: x 1163..1386, y 22..278  尺寸 224x257");
if (d.bbox) {
  const [x0,y0,x1,y1] = d.bbox;
  console.log("差集 vs DOM 矩形: x", x0, "..", x1, " y", y0, "..", y1);
  console.log("结论:", (x0>=1160&&x1<=1390&&y0>=18&&y1<=282) ? "差集完全落在导航 HUD 矩形内，且矩形外的像素一张不差" : "仍有溢出，需要进一步查");
}
ws.close(); chrome.kill(); process.exit(0);