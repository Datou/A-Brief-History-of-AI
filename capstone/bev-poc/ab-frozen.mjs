import { spawn } from "node:child_process";
import { writeFileSync } from "node:fs";
import { decodePNG } from "./pngstats.mjs";
const CHROME = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const PORT = 9395;
const chrome = spawn(CHROME, ["--headless=new","--enable-unsafe-swiftshader","--hide-scrollbars",
  `--remote-debugging-port=${PORT}`,"--window-size=1440,900","--force-device-scale-factor=1",
  "--user-data-dir=D:\\brilliant\\_scratch\\chrome-profile20","--no-first-run","--no-default-browser-check","about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let t = null;
for (let i = 0; i < 60; i++) { try { const l = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json(); t = l.find((x) => x.type === "page"); if (t) break; } catch {} await sleep(500); }
const ws = new WebSocket(t.webSocketDebuggerUrl);
let id = 0; const pend = new Map();
ws.addEventListener("message", (e) => { const m = JSON.parse(e.data); if (m.id && pend.has(m.id)) { pend.get(m.id)(m); pend.delete(m.id); } });
await new Promise((r) => ws.addEventListener("open", r));
const send = (mm, p = {}) => { const i = ++id; ws.send(JSON.stringify({ id: i, method: mm, params: p })); return new Promise((r) => pend.set(i, r)); };
const ev = async (e, ap = false) => { const r = await send("Runtime.evaluate", { expression: e, returnByValue: true, awaitPromise: ap });
  if (r.result?.exceptionDetails) return "EXC: " + (r.result.exceptionDetails.exception?.description||"").slice(0,200);
  return r.result?.result?.value; };
const shot = async (n) => { const s = await send("Page.captureScreenshot", { format: "png" }); writeFileSync("out/"+n, Buffer.from(s.result.data,"base64")); return "out/"+n; };
function diffStat(p1, p2) {
  const A = decodePNG(p1), B = decodePNG(p2), da = A.data, db = B.data;
  let n = 0, minX=1e9,maxX=-1,minY=1e9,maxY=-1;
  for (let y=0;y<800;y++) for (let x=0;x<1414;x++){ const k=(y*1414+x)*4;
    if (Math.abs(da[k]-db[k])+Math.abs(da[k+1]-db[k+1])+Math.abs(da[k+2]-db[k+2])>8){n++;if(x<minX)minX=x;if(x>maxX)maxX=x;if(y<minY)minY=y;if(y>maxY)maxY=y;} }
  return { n, bbox: n?[minX,minY,maxX,maxY]:null, size: n?[maxX-minX+1,maxY-minY+1]:null };
}
await send("Page.enable"); await send("Runtime.enable");
await send("Page.navigate", { url: "http://localhost:5173/?seed=42&world=city" });
for (let i = 0; i < 90; i++) { await sleep(1000); if ((await ev(`(()=>{const l=document.querySelector('#scene-loader');return l?String(l.hidden):'no'})()`)) === "true") break; }
await sleep(2500);

// 把不确定的 WebGL 图层和我的面板都藏掉，只留平台 DOM UI
await ev(`document.getElementById('sensor-panels').style.display='none';
          document.getElementById('world-canvas').style.visibility='hidden';`);
await sleep(600);
await ev(`document.querySelector('.navigation-hud').style.display=''`); await sleep(400);
const a = await shot("frozen-hud-on.png");
await ev(`document.querySelector('.navigation-hud').style.display='none'`); await sleep(400);
const b = await shot("frozen-hud-off.png");
const d1 = diffStat(a, b);
console.log("噪声底自检（同状态连拍两张，都应静止）:");
const a2 = await shot("frozen-hud-off-2.png");
console.log("  off vs off-2:", JSON.stringify(diffStat(b, a2)));
console.log("\n=== 冻结 WebGL 后 A/B（HUD 开 vs 关）===");
console.log("  变化像素:", d1.n, " 包围盒:", JSON.stringify(d1.bbox), " 尺寸:", JSON.stringify(d1.size));
console.log("  导航 HUD DOM 矩形: [1163,22,224,257]  -> 右下角 [1386,278]");
const [x0,y0,x1,y1] = d1.bbox || [0,0,0,0];
console.log("  差集是否恰好等于 HUD 矩形:",
  (x0>=1160 && y0>=18 && x1<=1390 && y1<=282) ? "是（差集完全落在 HUD 矩形内）" : "否");
// HUD 区域在两张图里的平均亮度：开=白玻璃卡片，关=页面底色
function meanIn(path, X0,Y0,X1,Y1) { const A = decodePNG(path), d = A.data; let s=0,c=0;
  for(let y=Y0;y<Y1;y++)for(let x=X0;x<X1;x++){const k=(y*1414+x)*4;s+=(d[k]+d[k+1]+d[k+2])/3;c++;} return +(s/c).toFixed(1); }
console.log("  HUD 区域平均亮度  开:", meanIn(a,1163,22,1387,279), " 关:", meanIn(b,1163,22,1387,279));
console.log("  该区域两图是否完全相同:", JSON.stringify(diffStat(a,b)).includes('"n":0') ? "是" : "否（有差集=HUD 确实被画过）");
ws.close(); chrome.kill(); process.exit(0);