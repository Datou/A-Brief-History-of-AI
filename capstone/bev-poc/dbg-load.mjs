import { spawn } from "node:child_process";
const CHROME = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const PORT = 9388;
const chrome = spawn(CHROME, ["--headless=new","--enable-unsafe-swiftshader","--hide-scrollbars",
  `--remote-debugging-port=${PORT}`,"--window-size=1200,800","--user-data-dir=D:\\brilliant\\_scratch\\chrome-profile7",
  "--no-first-run","--no-default-browser-check","about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let t = null;
for (let i = 0; i < 60; i++) { try { const l = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json(); t = l.find((x) => x.type === "page"); if (t) break; } catch {} await sleep(500); }
const ws = new WebSocket(t.webSocketDebuggerUrl);
let id = 0; const pend = new Map(); const msgs = [];
ws.addEventListener("message", (ev) => { const m = JSON.parse(ev.data);
  if (m.id && pend.has(m.id)) { pend.get(m.id)(m); pend.delete(m.id); return; }
  if (m.method === "Runtime.consoleAPICalled") msgs.push("[" + m.params.type + "] " + m.params.args.map((a) => a.value ?? a.description ?? a.type).join(" ").slice(0, 260));
  if (m.method === "Runtime.exceptionThrown") msgs.push("[异常] " + (m.params.exceptionDetails?.exception?.description || m.params.exceptionDetails?.text || "").slice(0, 300)); });
await new Promise((r) => ws.addEventListener("open", r));
const send = (mm, p = {}) => { const i = ++id; ws.send(JSON.stringify({ id: i, method: mm, params: p })); return new Promise((r) => pend.set(i, r)); };
const ev = async (e, ap = false) => (await send("Runtime.evaluate", { expression: e, returnByValue: true, awaitPromise: ap })).result?.result?.value;
await send("Page.enable"); await send("Runtime.enable");
await send("Page.navigate", { url: "http://localhost:5173/?seed=42&world=city" });
await sleep(14000);
console.log("loader 状态:", await ev(`(()=>{const l=document.querySelector('#scene-loader');return JSON.stringify({hidden:l?l.hidden:null, text:l?l.innerText.replace(/\s+/g,' ').slice(0,120):null, retry:l?!!l.querySelector('#loading-retry').offsetParent:null})})()`));
console.log("body class:", await ev(`document.body.className`));
console.log("canvas 数:", await ev(`document.querySelectorAll('canvas').length`));
console.log("\n控制台（全部）:");
for (const m of msgs) console.log("  " + m);
ws.close(); chrome.kill(); process.exit(0);