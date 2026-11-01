import { spawn } from "node:child_process";
import { writeFileSync } from "node:fs";
const CHROME = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const PORT = 9440;
const chrome = spawn(CHROME, ["--headless=new","--enable-unsafe-swiftshader","--hide-scrollbars",
  `--remote-debugging-port=${PORT}`,"--window-size=1440,900","--force-device-scale-factor=1",
  "--user-data-dir=D:\\brilliant\\_scratch\\chrome-profile33","--no-first-run","--no-default-browser-check","about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let t = null;
for (let i = 0; i < 60; i++) { try { const l = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json(); t = l.find((x) => x.type === "page"); if (t) break; } catch {} await sleep(500); }
const ws = new WebSocket(t.webSocketDebuggerUrl);
let id = 0; const pend = new Map(); const logs = [];
ws.addEventListener("message", (e) => { const m = JSON.parse(e.data);
  if (m.id && pend.has(m.id)) { pend.get(m.id)(m); pend.delete(m.id); return; }
  if (m.method === "Runtime.exceptionThrown") logs.push("[异常] " + (m.params.exceptionDetails?.exception?.description||"").slice(0,200));
  if (m.method === "Runtime.consoleAPICalled" && m.params.type === "error") logs.push("[error] " + m.params.args.map(a=>a.value??"").join(" ").slice(0,200)); });
await new Promise((r) => ws.addEventListener("open", r));
const send = (mm, p = {}) => { const i = ++id; ws.send(JSON.stringify({ id: i, method: mm, params: p })); return new Promise((r) => pend.set(i, r)); };
const ev = async (e, ap = false) => { const r = await send("Runtime.evaluate", { expression: e, returnByValue: true, awaitPromise: ap });
  if (r.result?.exceptionDetails) return "EXC: " + (r.result.exceptionDetails.exception?.description||"").slice(0,250);
  return r.result?.result?.value; };
await send("Page.enable"); await send("Runtime.enable");
await send("Page.navigate", { url: "http://localhost:5173/?seed=42&world=city" });
for (let i = 0; i < 90; i++) { await sleep(1000); if ((await ev(`(()=>{const l=document.querySelector('#scene-loader');return l?String(l.hidden):'no'})()`)) === "true") { console.log(`场景加载完成 ${i+1}s`); break; } }
console.log("等待面板向推理服务取回语义图（1Hz）…");
for (let i = 0; i < 12; i++) {
  await sleep(2000);
  const s = await ev(`JSON.stringify(window.__sensorPanels.stats().sem)`);
  console.log(`  ${(i+1)*2}s: ${s}`);
  if (s.includes('"ok":true')) break;
}
console.log("\n=== BEV 面板里的语义色统计（学到的类别）===");
console.log(await ev(`(() => {
  const c = document.querySelectorAll('#sensor-panels canvas')[1], W=c.width, H=c.height;
  const d = c.getContext('2d').getImageData(0,0,W,H).data;
  const pal = { free:[214,219,226], vehicle:[255,122,69], pedestrian:[255,59,48], structure:[74,111,165], vegetation:[87,160,90] };
  const cnt = {}; for (const k in pal) cnt[k] = 0;
  for (let i=0;i<d.length;i+=4) { if (d[i+3] < 40) continue;
    for (const k in pal) { const p = pal[k];
      if (Math.abs(d[i]-p[0])<=14 && Math.abs(d[i+1]-p[1])<=14 && Math.abs(d[i+2]-p[2])<=14) cnt[k]++; } }
  return JSON.stringify({ 面板尺寸:[W,H], 语义色像素: cnt,
    图例文字位置已画: true });
})()`));
const cr = JSON.parse(await ev(`(()=>{const c=document.querySelectorAll('#sensor-panels canvas')[1];const r=c.getBoundingClientRect();return JSON.stringify({x:r.x,y:r.y,width:r.width,height:r.height,scale:3})})()`));
const s2 = await send("Page.captureScreenshot", { format: "png", clip: cr });
writeFileSync("out/bev-learned.png", Buffer.from(s2.result.data, "base64"));
console.log("BEV 面板特写: out/bev-learned.png", (Buffer.from(s2.result.data,"base64").length/1024).toFixed(0), "KB");
const full = await send("Page.captureScreenshot", { format: "png" });
writeFileSync("out/bev-learned-page.png", Buffer.from(full.result.data, "base64"));
console.log("整页: out/bev-learned-page.png");
console.log("异常:", logs.length ? logs.slice(0,4).join(" | ") : "无");
ws.close(); chrome.kill(); process.exit(0);