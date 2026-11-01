import { spawn } from "node:child_process";
import { writeFileSync } from "node:fs";
const CHROME = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const PORT = 9400;
const chrome = spawn(CHROME, ["--headless=new","--enable-unsafe-swiftshader","--hide-scrollbars",
  `--remote-debugging-port=${PORT}`,"--window-size=1440,900","--force-device-scale-factor=1",
  "--user-data-dir=D:\\brilliant\\_scratch\\chrome-profile22","--no-first-run","--no-default-browser-check","about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let t = null;
for (let i = 0; i < 60; i++) { try { const l = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json(); t = l.find((x) => x.type === "page"); if (t) break; } catch {} await sleep(500); }
const ws = new WebSocket(t.webSocketDebuggerUrl);
let id = 0; const pend = new Map(); const logs = [];
ws.addEventListener("message", (e) => { const m = JSON.parse(e.data);
  if (m.id && pend.has(m.id)) { pend.get(m.id)(m); pend.delete(m.id); return; }
  if (m.method === "Runtime.exceptionThrown") logs.push("[异常] " + (m.params.exceptionDetails?.exception?.description||"").slice(0,160));
  if (m.method === "Runtime.consoleAPICalled" && m.params.type === "error") logs.push("[console.error] " + m.params.args.map(a=>a.value??"").join(" ").slice(0,160)); });
await new Promise((r) => ws.addEventListener("open", r));
const send = (mm, p = {}) => { const i = ++id; ws.send(JSON.stringify({ id: i, method: mm, params: p })); return new Promise((r) => pend.set(i, r)); };
const ev = async (e, ap = false) => { const r = await send("Runtime.evaluate", { expression: e, returnByValue: true, awaitPromise: ap });
  if (r.result?.exceptionDetails) return "EXC: " + (r.result.exceptionDetails.exception?.description||"").slice(0,200);
  return r.result?.result?.value; };
const clipShot = async (sel, scale, name) => {
  const r = await ev(`(()=>{const e=document.querySelector(${JSON.stringify(sel)});const b=e.getBoundingClientRect();return JSON.stringify({x:b.x,y:b.y,width:b.width,height:b.height})})()`);
  const cr = JSON.parse(r);
  const s = await send("Page.captureScreenshot", { format: "png", clip: { ...cr, scale } });
  writeFileSync("out/"+name, Buffer.from(s.result.data, "base64"));
  return (Buffer.from(s.result.data,"base64").length/1024).toFixed(0) + " KB";
};
await send("Page.enable"); await send("Runtime.enable");
await send("Page.navigate", { url: "http://localhost:5173/?seed=42&world=city" });
for (let i = 0; i < 90; i++) { await sleep(1000); if ((await ev(`(()=>{const l=document.querySelector('#scene-loader');return l?String(l.hidden):'no'})()`)) === "true") { console.log(`场景加载完成 ${i+1}s`); break; } }
await sleep(3500);

console.log("\n=== 最终状态 ===");
console.log(await ev(`(() => {
  const nh=document.querySelector('.navigation-hud'), sp=document.getElementById('sensor-panels');
  const bar=document.querySelector('.topbar'), sr=sp.getBoundingClientRect(), br=bar.getBoundingClientRect();
  const names=['navi','bev','cam','lidar'];
  return JSON.stringify({
    右侧平台导航HUD: nh ? getComputedStyle(nh).display + ' (矩形 ' + Math.round(nh.getBoundingClientRect().width) + 'x' + Math.round(nh.getBoundingClientRect().height) + ')' : '不存在',
    面板列: { 位置:[Math.round(sr.x),Math.round(sr.y)], 尺寸:[Math.round(sr.width),Math.round(sr.height)], 缩放:sp.dataset.scale,
              与topbar重叠: sr.top < br.bottom, topbar底边:Math.round(br.bottom) },
    面板: [...sp.children].map((c,i)=>({ 名称:names[i], 屏幕:[Math.round(c.getBoundingClientRect().width),Math.round(c.getBoundingClientRect().height)], 缓冲:[c.width,c.height] })),
    navi面板数据: sp.children[0].__dbg,
    帧统计: window.__sensorPanels.stats() }, null, 1);
})()`));
console.log("\nnavi 特写(3x): out/navi-final.png", await clipShot('#sensor-panels canvas', 3, 'navi-final.png'));
console.log("四联面板(2x): out/panels-4up.png", await clipShot('#sensor-panels', 2, 'panels-4up.png'));
const s = await send("Page.captureScreenshot", { format: "png" });
writeFileSync("out/final-page.png", Buffer.from(s.result.data,"base64"));
console.log("整页: out/final-page.png", (Buffer.from(s.result.data,"base64").length/1024).toFixed(0),"KB");
console.log("异常:", logs.length ? logs.join(" | ") : "无");
ws.close(); chrome.kill(); process.exit(0);