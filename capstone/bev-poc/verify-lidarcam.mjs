import { spawn } from "node:child_process";
import { writeFileSync } from "node:fs";
const CHROME = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const PORT = 9460;
const chrome = spawn(CHROME, ["--headless=new","--enable-unsafe-swiftshader","--hide-scrollbars",
  `--remote-debugging-port=${PORT}`,"--window-size=1440,900","--force-device-scale-factor=1",
  "--user-data-dir=D:\\brilliant\\_scratch\\chrome-profile40","--no-first-run","--no-default-browser-check","about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let t = null;
for (let i = 0; i < 60; i++) { try { const l = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json(); t = l.find((x) => x.type === "page"); if (t) break; } catch {} await sleep(500); }
const ws = new WebSocket(t.webSocketDebuggerUrl);
let id = 0; const pend = new Map(); const logs = [];
ws.addEventListener("message", (e) => { const m = JSON.parse(e.data);
  if (m.id && pend.has(m.id)) { pend.get(m.id)(m); pend.delete(m.id); return; }
  if (m.method === "Runtime.exceptionThrown") logs.push("[异常] " + (m.params.exceptionDetails?.exception?.description||"").slice(0,220));
  if (m.method === "Runtime.consoleAPICalled" && m.params.type === "error") logs.push("[error] " + m.params.args.map(a=>a.value??"").join(" ").slice(0,220)); });
await new Promise((r) => ws.addEventListener("open", r));
const send = (mm, p = {}) => { const i = ++id; ws.send(JSON.stringify({ id: i, method: mm, params: p })); return new Promise((r) => pend.set(i, r)); };
const ev = async (e, ap = false) => { const r = await send("Runtime.evaluate", { expression: e, returnByValue: true, awaitPromise: ap });
  if (r.result?.exceptionDetails) return "EXC: " + (r.result.exceptionDetails.exception?.description||"").slice(0,300);
  return r.result?.result?.value; };
await send("Page.enable"); await send("Runtime.enable");
await send("Page.navigate", { url: "http://localhost:5173/?seed=42&world=city" });
let ready = false;
for (let i = 0; i < 90; i++) { await sleep(1000); if ((await ev(`(()=>{const l=document.querySelector('#scene-loader');return l?String(l.hidden):'no'})()`)) === "true") { ready = true; console.log(`场景加载完成 ${i+1}s`); break; } }
if (!ready) { console.log("!! 未加载", logs.slice(0,4).join(" | ")); ws.close(); chrome.kill(); process.exit(1); }
await sleep(6000);
console.log("\n=== 面板统计（含新的 lidar 面板指标）===");
console.log(await ev(`JSON.stringify(window.__sensorPanels.stats())`));
console.log("\n=== 跨模态一致性（相邻已绘制像素的颜色差：雷达重建 vs 相机）===");
console.log(await ev(`JSON.stringify(window.__sensorPanels.lidarConsistency())`));
console.log("\n=== 两张面板的像素统计对比（亮度应接近 = lidar 面板已是相机观感）===");
console.log(await ev(`(() => {
  const out = {};
  for (const [name, idx] of [["cam", 2], ["lidar", 3]]) {
    const c = document.querySelectorAll('#sensor-panels canvas')[idx];
    const d = c.getContext('2d').getImageData(0,0,c.width,c.height).data;
    let sum = 0, n = 0; const col = new Set();
    for (let k = 0; k < d.length; k += 4) { sum += (d[k]+d[k+1]+d[k+2])/3; n++; col.add((d[k]>>3)+','+(d[k+1]>>3)+','+(d[k+2]>>3)); }
    out[name] = { meanLuma: +(sum/n).toFixed(1), colors: col.size };
  }
  return JSON.stringify(out);
})()`));
console.log("\n异常:", logs.length ? logs.slice(0,4).join(" | ") : "无");
const clip = async (idx, name) => {
  const cr = JSON.parse(await ev(`(()=>{const c=document.querySelectorAll('#sensor-panels canvas')[${idx}];const r=c.getBoundingClientRect();return JSON.stringify({x:r.x,y:r.y,width:r.width,height:r.height,scale:4})})()`));
  const s = await send("Page.captureScreenshot", { format: "png", clip: cr });
  writeFileSync(name, Buffer.from(s.result.data, "base64"));
  return (Buffer.from(s.result.data,"base64").length/1024).toFixed(0);
};
console.log("cam 特写:", await clip(2, "out/panel-cam-4x.png"), "KB");
console.log("lidar 特写:", await clip(3, "out/panel-lidar-4x.png"), "KB");
ws.close(); chrome.kill(); process.exit(0);