import { spawn } from "node:child_process";
import { writeFileSync } from "node:fs";
const CHROME = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const PORT = 9430;
const chrome = spawn(CHROME, ["--headless=new","--enable-unsafe-swiftshader","--hide-scrollbars",
  `--remote-debugging-port=${PORT}`,"--window-size=1440,900","--force-device-scale-factor=1",
  "--user-data-dir=D:\\brilliant\\_scratch\\chrome-profile31","--no-first-run","--no-default-browser-check","about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let t = null;
for (let i = 0; i < 60; i++) { try { const l = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json(); t = l.find((x) => x.type === "page"); if (t) break; } catch {} await sleep(500); }
const ws = new WebSocket(t.webSocketDebuggerUrl);
let id = 0; const pend = new Map(); const logs = [];
ws.addEventListener("message", (e) => { const m = JSON.parse(e.data);
  if (m.id && pend.has(m.id)) { pend.get(m.id)(m); pend.delete(m.id); return; }
  if (m.method === "Runtime.exceptionThrown") logs.push("[异常] " + (m.params.exceptionDetails?.exception?.description||"").slice(0,220));
  if (m.method === "Runtime.consoleAPICalled" && m.params.type === "error") logs.push("[error] " + m.params.args.map(a=>a.value??a.description??"").join(" ").slice(0,220)); });
await new Promise((r) => ws.addEventListener("open", r));
const send = (mm, p = {}) => { const i = ++id; ws.send(JSON.stringify({ id: i, method: mm, params: p })); return new Promise((r) => pend.set(i, r)); };
const ev = async (e, ap = false) => { const r = await send("Runtime.evaluate", { expression: e, returnByValue: true, awaitPromise: ap });
  if (r.result?.exceptionDetails) return "EXC: " + (r.result.exceptionDetails.exception?.description||"").slice(0,250);
  return r.result?.result?.value; };
await send("Page.enable"); await send("Runtime.enable");
await send("Page.navigate", { url: "http://localhost:5173/?seed=42&world=city" });
let ready = false;
for (let i = 0; i < 90; i++) { await sleep(1000); if ((await ev(`(()=>{const l=document.querySelector('#scene-loader');return l?String(l.hidden):'no'})()`)) === "true") { ready = true; console.log(`场景加载完成 ${i+1}s`); break; } }
if (!ready) { console.log("!! 未加载（重构可能坏了）", logs.slice(0,4).join(" | ")); ws.close(); chrome.kill(); process.exit(1); }
await sleep(4000);
console.log("\n=== ① 面板状态（服务未启动，应优雅降级）===");
console.log(await ev(`JSON.stringify(window.__sensorPanels.stats())`));
await sleep(1500);
console.log("1.5s后:", await ev(`JSON.stringify(window.__sensorPanels.stats())`));

console.log("\n=== ② 注入合成语义图（全 vehicle）核对贴地投影 ===");
console.log(await ev(`(() => { const c = document.querySelectorAll('#sensor-panels canvas')[1];
  window.__sensorPanels.setSem(new Uint8Array(65536).fill(2));
  return "injected"; })()`));
await sleep(1200);
console.log(await ev(`(() => {
  const c = document.querySelectorAll('#sensor-panels canvas')[1], W = c.width, H = c.height;
  const d = c.getContext('2d').getImageData(0,0,W,H).data;
  const isOrange = (r,g,b) => Math.abs(r-255)<=26 && Math.abs(g-122)<=26 && Math.abs(b-69)<=26;
  let total = 0, minY = 1e9, maxY = -1; const rows = [];
  for (let y=0;y<H;y++) { let run=0, first=-1, last=-1;
    for (let x=0;x<W;x++) { const k=(y*W+x)*4;
      if (isOrange(d[k],d[k+1],d[k+2])) { total++; run++; if(first<0)first=x; last=x; } }
    if (run>0) { if(y<minY)minY=y; if(y>maxY)maxY=y; rows.push([y,run,first,last]); } }
  const pick = [0, 0.25, 0.5, 0.75, 1].map(f => rows.length ? rows[Math.min(rows.length-1, Math.floor(f*(rows.length-1)))] : null);
  // 单一“全车”图应当填满可见地面区域；透视下越靠下(越近)越宽
  const mono = rows.length > 1 ? rows.slice(1).every((r,i) => r[1] >= rows[i][1] - 2) : null;
  return JSON.stringify({ 橙色像素: total, 覆盖行: [minY, maxY], 行数: rows.length,
    抽样行: pick, 宽度随行号单调不减: mono,
    面板: [W,H] });
})()`));
console.log("\n异常:", logs.length ? logs.slice(0,5).join(" | ") : "无");
const cr = JSON.parse(await ev(`(()=>{const c=document.querySelectorAll('#sensor-panels canvas')[1];const r=c.getBoundingClientRect();return JSON.stringify({x:r.x,y:r.y,width:r.width,height:r.height,scale:3})})()`));
const s2 = await send("Page.captureScreenshot", { format: "png", clip: cr });
writeFileSync("out/bev-semantic-synthetic.png", Buffer.from(s2.result.data, "base64"));
console.log("BEV 面板特写: out/bev-semantic-synthetic.png", (Buffer.from(s2.result.data,"base64").length/1024).toFixed(0), "KB");
ws.close(); chrome.kill(); process.exit(0);