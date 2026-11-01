import { spawn } from "node:child_process";
import { writeFileSync } from "node:fs";
const CHROME = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const PORT = 9412;
const chrome = spawn(CHROME, ["--headless=new","--enable-unsafe-swiftshader","--hide-scrollbars",
  `--remote-debugging-port=${PORT}`,"--window-size=1440,900","--force-device-scale-factor=1",
  "--user-data-dir=D:\\brilliant\\_scratch\\chrome-profile28","--no-first-run","--no-default-browser-check","about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let t = null;
for (let i = 0; i < 60; i++) { try { const l = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json(); t = l.find((x) => x.type === "page"); if (t) break; } catch {} await sleep(500); }
const ws = new WebSocket(t.webSocketDebuggerUrl);
let id = 0; const pend = new Map(); const logs = [];
ws.addEventListener("message", (e) => { const m = JSON.parse(e.data);
  if (m.id && pend.has(m.id)) { pend.get(m.id)(m); pend.delete(m.id); return; }
  if (m.method === "Runtime.exceptionThrown") logs.push("[异常] " + (m.params.exceptionDetails?.exception?.description||"").slice(0,160));
  if (m.method === "Runtime.consoleAPICalled" && m.params.type !== "log") logs.push("["+m.params.type+"] " + m.params.args.map(a=>a.value??"").join(" ").slice(0,140)); });
await new Promise((r) => ws.addEventListener("open", r));
const send = (mm, p = {}) => { const i = ++id; ws.send(JSON.stringify({ id: i, method: mm, params: p })); return new Promise((r) => pend.set(i, r)); };
const ev = async (e, ap = false) => { const r = await send("Runtime.evaluate", { expression: e, returnByValue: true, awaitPromise: ap });
  if (r.result?.exceptionDetails) return "EXC: " + (r.result.exceptionDetails.exception?.description||"").slice(0,200);
  return r.result?.result?.value; };
const shot = async (n, clip) => { const s = await send("Page.captureScreenshot", clip ? { format: "png", clip } : { format: "png" });
  writeFileSync("out/"+n, Buffer.from(s.result.data,"base64")); return (Buffer.from(s.result.data,"base64").length/1024).toFixed(0); };
await send("Page.enable"); await send("Runtime.enable");
await send("Page.navigate", { url: "http://localhost:5173/?seed=42&world=city" });
for (let i = 0; i < 90; i++) { await sleep(1000); if ((await ev(`(()=>{const l=document.querySelector('#scene-loader');return l?String(l.hidden):'no'})()`)) === "true") break; }
console.log("等待主画布尺寸自纠（加载后会先渲在 300x150，几秒后才 setSize）…");
for (let i = 0; i < 20; i++) {
  const s = await ev(`(async()=>{const m=await import('/src/main.js');const g=m.scene.renderer.getContext();return g.drawingBufferWidth+'x'+g.drawingBufferHeight})()`, true);
  if (s === "1414x800") { console.log(`  ${i+1}s 后 drawingBuffer = ${s} ✓`); break; }
  await sleep(1000);
}
await sleep(2500);

console.log("\n=== cam 面板（修后）===");
console.log(await ev(`(() => {
  const c = document.querySelectorAll('#sensor-panels canvas')[2], W=c.width, H=c.height;
  const d = c.getContext('2d').getImageData(0,0,W,H).data;
  let sum=0, dark20=0, dark60=0, maxL=0; const cnt={};
  for(let k=0;k<d.length;k+=4){const L=0.2126*d[k]+0.7152*d[k+1]+0.0722*d[k+2];
    sum+=L; if(L<20)dark20++; if(L<60)dark60++; if(L>maxL)maxL=L;
    const key=(d[k]>>4)+','+(d[k+1]>>4)+','+(d[k+2]>>4); cnt[key]=(cnt[key]||0)+1;}
  const n=d.length/4;
  const top=Object.entries(cnt).sort((a,b)=>b[1]-a[1]).slice(0,4).map(([k,v])=>k+':'+(100*v/n).toFixed(1)+'%');
  return JSON.stringify({ 平均亮度:+(sum/n).toFixed(1), 最亮:+maxL.toFixed(0),
    暗部L20占比:+(100*dark20/n).toFixed(1), 暗部L60占比:+(100*dark60/n).toFixed(1), 主色: top });
})()`));

console.log("\n=== 面板帧统计（GPU pass 成本）===");
console.log("现在:", await ev(`JSON.stringify(window.__sensorPanels.stats())`));
await sleep(2500);
console.log("2.5s后:", await ev(`JSON.stringify(window.__sensorPanels.stats())`));
console.log("\n日志:", logs.length ? logs.slice(0,6).join(" | ") : "无");
const kb1 = await shot("after-color-fix.png");
console.log("整页: out/after-color-fix.png", kb1, "KB");
const cr = JSON.parse(await ev(`(()=>{const c=document.querySelectorAll('#sensor-panels canvas')[2];const r=c.getBoundingClientRect();return JSON.stringify({x:r.x,y:r.y,width:r.width,height:r.height,scale:3})})()`));
const kb2 = await shot("cam-panel-after.png", cr);
console.log("cam 面板特写(3x): out/cam-panel-after.png", kb2, "KB");
ws.close(); chrome.kill(); process.exit(0);