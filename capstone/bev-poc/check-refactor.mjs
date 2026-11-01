import { spawn } from "node:child_process";
import { writeFileSync } from "node:fs";
const CHROME = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const PORT = 9420;
const chrome = spawn(CHROME, ["--headless=new","--enable-unsafe-swiftshader","--hide-scrollbars",
  `--remote-debugging-port=${PORT}`,"--window-size=1440,900","--force-device-scale-factor=1",
  "--user-data-dir=D:\\brilliant\\_scratch\\chrome-profile30","--no-first-run","--no-default-browser-check","about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let t = null;
for (let i = 0; i < 60; i++) { try { const l = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json(); t = l.find((x) => x.type === "page"); if (t) break; } catch {} await sleep(500); }
const ws = new WebSocket(t.webSocketDebuggerUrl);
let id = 0; const pend = new Map(); const logs = [];
ws.addEventListener("message", (e) => { const m = JSON.parse(e.data);
  if (m.id && pend.has(m.id)) { pend.get(m.id)(m); pend.delete(m.id); return; }
  if (m.method === "Runtime.exceptionThrown") logs.push("[异常] " + (m.params.exceptionDetails?.exception?.description||"").slice(0,200));
  if (m.method === "Runtime.consoleAPICalled" && m.params.type === "error") logs.push("[error] " + m.params.args.map(a=>a.value??"").join(" ").slice(0,200));
  if (m.method === "Runtime.consoleAPICalled" && m.params.type === "warning" && String(m.params.args[0]?.value||"").includes("sensor-panels")) logs.push("[warn] " + m.params.args.map(a=>a.value??"").join(" ").slice(0,200)); });
await new Promise((r) => ws.addEventListener("open", r));
const send = (mm, p = {}) => { const i = ++id; ws.send(JSON.stringify({ id: i, method: mm, params: p })); return new Promise((r) => pend.set(i, r)); };
const ev = async (e, ap = false) => { const r = await send("Runtime.evaluate", { expression: e, returnByValue: true, awaitPromise: ap });
  if (r.result?.exceptionDetails) return "EXC: " + (r.result.exceptionDetails.exception?.description||"").slice(0,250);
  return r.result?.result?.value; };
await send("Page.enable"); await send("Runtime.enable");
await send("Page.navigate", { url: "http://localhost:5173/?seed=42&world=city" });
let ready = false;
for (let i = 0; i < 90; i++) { await sleep(1000); if ((await ev(`(()=>{const l=document.querySelector('#scene-loader');return l?String(l.hidden):'no'})()`)) === "true") { ready = true; console.log(`场景加载完成 ${i+1}s`); break; } }
if (!ready) { console.log("!! 未加载完成 —— 重构可能破坏了模块", logs.slice(0,4).join(" | ")); ws.close(); chrome.kill(); process.exit(1); }
await sleep(4000);
console.log("面板统计:", await ev(`JSON.stringify(window.__sensorPanels.stats())`));
await sleep(2500);
console.log("2.5s后:", await ev(`JSON.stringify(window.__sensorPanels.stats())`));
console.log("四联非空:", await ev(`(() => { const out=[]; document.querySelectorAll('#sensor-panels canvas').forEach((c,i)=>{const d=c.getContext('2d').getImageData(0,0,c.width,c.height).data; const s=new Set(); for(let k=0;k<d.length;k+=4) s.add((d[k]>>4)+','+(d[k+1]>>4)+','+(d[k+2]>>4)); out.push(i+':'+s.size);}); return out.join('  '); })()`));
console.log("异常:", logs.length ? logs.slice(0,5).join(" | ") : "无");
ws.close(); chrome.kill(); process.exit(0);