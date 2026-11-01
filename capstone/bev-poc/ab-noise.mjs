import { spawn } from "node:child_process";
import { writeFileSync } from "node:fs";
import { decodePNG } from "./pngstats.mjs";
const CHROME = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const PORT = 9391;
const chrome = spawn(CHROME, ["--headless=new","--enable-unsafe-swiftshader","--hide-scrollbars",
  `--remote-debugging-port=${PORT}`,"--window-size=1440,900","--force-device-scale-factor=1",
  "--user-data-dir=D:\\brilliant\\_scratch\\chrome-profile18","--no-first-run","--no-default-browser-check","about:blank"], { stdio: "ignore" });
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
const shot = async (name) => { const s = await send("Page.captureScreenshot", { format: "png" });
  writeFileSync("out/" + name, Buffer.from(s.result.data, "base64")); return "out/" + name; };
function diff(p1, p2, x0 = 0, y0 = 0, x1 = 1414, y1 = 800) {
  const A = decodePNG(p1), B = decodePNG(p2);
  const da = A.data || A.pixels || A.rgba, db = B.data || B.pixels || B.rgba;
  let n = 0, minX = 1e9, maxX = -1, minY = 1e9, maxY = -1;
  for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) { const k = (y*1414+x)*4;
    if (Math.abs(da[k]-db[k]) + Math.abs(da[k+1]-db[k+1]) + Math.abs(da[k+2]-db[k+2]) > 12) {
      n++; if(x<minX)minX=x; if(x>maxX)maxX=x; if(y<minY)minY=y; if(y>maxY)maxY=y; } }
  return { n, bbox: n ? [minX, minY, maxX, maxY] : null };
}
await send("Page.enable"); await send("Runtime.enable");
await send("Page.navigate", { url: "http://localhost:5173/?seed=42&world=city" });
for (let i = 0; i < 90; i++) { await sleep(1000); if ((await ev(`(()=>{const l=document.querySelector('#scene-loader');return l?String(l.hidden):'no'})()`)) === "true") break; }
await sleep(2500);
await ev(`document.getElementById('sensor-panels').style.display='none'`);
await sleep(500);
await ev(`document.querySelector('.navigation-hud').style.display=''`);  // HUD 打开
await sleep(400);
const c1 = await shot("nf-1.png");
await sleep(600);
const c2 = await shot("nf-2.png");                       // 同状态连拍两张
await ev(`document.querySelector('.navigation-hud').style.display='none'`);  // 关掉 HUD
await sleep(600);
const c3 = await shot("nf-3.png");
console.log("噪声底（同状态连拍，HUD 开着）:", JSON.stringify(diff(c1, c2)));
console.log("切 HUD 显隐（A->B，仅此一处变化）:", JSON.stringify(diff(c2, c3)));
console.log("只统计 HUD 矩形内 (1163,22,224,257):", JSON.stringify(diff(c2, c3, 1163, 22, 1387, 279)));
console.log("只统计 HUD 矩形外:", (() => {
  const A = decodePNG(c2), B = decodePNG(c3);
  const da = A.data, db = B.data; let n = 0, minX=1e9,maxX=-1,minY=1e9,maxY=-1;
  for (let y=0;y<800;y++) for (let x=0;x<1414;x++){ const inHud = x>=1163&&x<1387&&y>=22&&y<279; if(inHud) continue;
    const k=(y*1414+x)*4; if (Math.abs(da[k]-db[k])+Math.abs(da[k+1]-db[k+1])+Math.abs(da[k+2]-db[k+2])>12){n++;if(x<minX)minX=x;if(x>maxX)maxX=x;if(y<minY)minY=y;if(y>maxY)maxY=y;} }
  return JSON.stringify({ n, bbox: n?[minX,minY,maxX,maxY]:null });
})());
ws.close(); chrome.kill(); process.exit(0);