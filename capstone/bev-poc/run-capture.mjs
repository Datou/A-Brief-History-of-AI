// run-capture.mjs — CDP 驱动：打开空白页，注入抓取模块，抓"同 tick 双模态"帧。
import { spawn } from "node:child_process";
const CHROME = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const PORT = +(process.env.CDP || 9450);
const ARGS = JSON.parse(process.env.CAP_ARGS || "{}");
const chrome = spawn(CHROME, ["--headless=new", "--enable-unsafe-swiftshader", "--hide-scrollbars",
  `--remote-debugging-port=${PORT}`, "--window-size=800,600", "--force-device-scale-factor=1",
  "--user-data-dir=D:\\brilliant\\_scratch\\chrome-capture", "--no-first-run", "--no-default-browser-check", "about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let t = null;
for (let i = 0; i < 60; i++) { try { const l = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json(); t = l.find((x) => x.type === "page"); if (t) break; } catch {} await sleep(500); }
if (!t) { console.log("chrome 未就绪"); chrome.kill(); process.exit(1); }
const ws = new WebSocket(t.webSocketDebuggerUrl);
let id = 0; const pend = new Map(); const logs = [];
ws.addEventListener("message", (e) => { const m = JSON.parse(e.data);
  if (m.id && pend.has(m.id)) { pend.get(m.id)(m); pend.delete(m.id); return; }
  if (m.method === "Runtime.exceptionThrown") logs.push("[异常] " + (m.params.exceptionDetails?.exception?.description || "").slice(0, 300));
  if (m.method === "Runtime.consoleAPICalled" && m.params.type === "error") logs.push("[error] " + m.params.args.map(a=>a.value??a.description??"").join(" ").slice(0, 300)); });
await new Promise((r) => ws.addEventListener("open", r));
const send = (mm, p = {}) => { const i = ++id; ws.send(JSON.stringify({ id: i, method: mm, params: p })); return new Promise((r) => pend.set(i, r)); };
const ev = async (e, ap = false) => { const r = await send("Runtime.evaluate", { expression: e, returnByValue: true, awaitPromise: ap });
  if (r.result?.exceptionDetails) return "EXC: " + (r.result.exceptionDetails.exception?.description || "").slice(0, 400);
  return r.result?.result?.value; };
await send("Page.enable"); await send("Runtime.enable");
await send("Page.navigate", { url: "http://localhost:5173/capture.html" });
for (let i = 0; i < 30; i++) { await sleep(500); if (await ev(`String(window.__ready === true)` ) === "true") break; }
console.log("页面就绪, 开始抓取…");
const expr = `(async () => {
  const m = await import('/src/capture-fusion.js');
  const r = await m.captureFusion(${JSON.stringify(ARGS)});
  return JSON.stringify(r);
})()`;
const p = ev(expr, true);
let last = 0;
for (let i = 0; i < 600; i++) {
  await sleep(5000);
  const s = await ev(`JSON.stringify(window.__cap || null)`);
  if (s && s !== "null") {
    const o = JSON.parse(s);
    if (o.written !== last) { last = o.written; console.log(`  ${o.written} 帧 (跳过 ${o.skipped}) 阶段=${o.phase}`); }
  }
  const done = await Promise.race([p.then(() => true), sleep(1).then(() => false)]);
  if (done) break;
}
const res = await p;
console.log("结果:", res);
if (logs.length) console.log("日志:", logs.slice(0, 5).join(" | "));
ws.close(); chrome.kill(); process.exit(0);