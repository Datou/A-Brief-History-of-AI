import { spawn } from "node:child_process";
import { writeFileSync } from "node:fs";
const CHROME = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const PORT = 9432;
const chrome = spawn(CHROME, ["--headless=new","--enable-unsafe-swiftshader","--hide-scrollbars",
  `--remote-debugging-port=${PORT}`,"--window-size=1440,900","--force-device-scale-factor=1",
  "--user-data-dir=D:\\brilliant\\_scratch\\chrome-profile32","--no-first-run","--no-default-browser-check","about:blank"], { stdio: "ignore" });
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
await sleep(3500);
console.log("注入前 sem:", await ev(`JSON.stringify(window.__sensorPanels.stats().sem)`));
await ev(`window.__sensorPanels.setSem(new Uint8Array(65536).fill(2))`);
await sleep(700);
console.log("注入后 sem:", await ev(`JSON.stringify(window.__sensorPanels.stats().sem)`));
console.log(await ev(`(() => {
  const c = document.querySelectorAll('#sensor-panels canvas')[1], W = c.width, H = c.height;
  const d = c.getContext('2d').getImageData(0,0,W,H).data;
  const isOrange = (r,g,b) => Math.abs(r-255)<=30 && Math.abs(g-122)<=30 && Math.abs(b-69)<=30;
  let total = 0, minY = 1e9, maxY = -1; const rows = [];
  for (let y=0;y<H;y++) { let run=0, first=-1, last=-1;
    for (let x=0;x<W;x++) { const k=(y*W+x)*4;
      if (isOrange(d[k],d[k+1],d[k+2])) { total++; run++; if(first<0)first=x; last=x; } }
    if (run>0) { if(y<minY)minY=y; if(y>maxY)maxY=y; rows.push([y,run,first,last]); } }
  const pick = [0,0.25,0.5,0.75,1].filter(f=>rows.length).map(f => rows[Math.min(rows.length-1, Math.floor(f*(rows.length-1)))]);
  const mono = rows.length > 2 ? rows.slice(1).every((r,i) => r[1] >= rows[i][1] - 3) : null;
  return JSON.stringify({ 橙色像素: total, 覆盖行: rows.length ? [minY, maxY] : null, 行数: rows.length,
    抽样行_y_run_x范围: pick, 宽度随行号单调不减: mono });
})()`));
const cr = JSON.parse(await ev(`(()=>{const c=document.querySelectorAll('#sensor-panels canvas')[1];const r=c.getBoundingClientRect();return JSON.stringify({x:r.x,y:r.y,width:r.width,height:r.height,scale:3})})()`));
const s2 = await send("Page.captureScreenshot", { format: "png", clip: cr });
writeFileSync("out/bev-semantic-synthetic.png", Buffer.from(s2.result.data, "base64"));
console.log("特写: out/bev-semantic-synthetic.png", (Buffer.from(s2.result.data,"base64").length/1024).toFixed(0), "KB");
ws.close(); chrome.kill(); process.exit(0);