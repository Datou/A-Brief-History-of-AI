import { spawn } from "node:child_process";
const CHROME = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const PORT = 9384;
const chrome = spawn(CHROME, ["--headless=new","--enable-unsafe-swiftshader","--hide-scrollbars",
  `--remote-debugging-port=${PORT}`,"--window-size=1440,900","--force-device-scale-factor=1",
  "--user-data-dir=D:\\brilliant\\_scratch\\chrome-profile14","--no-first-run","--no-default-browser-check","about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let t = null;
for (let i = 0; i < 60; i++) { try { const l = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json(); t = l.find((x) => x.type === "page"); if (t) break; } catch {} await sleep(500); }
const ws = new WebSocket(t.webSocketDebuggerUrl);
let id = 0; const pend = new Map();
ws.addEventListener("message", (e) => { const m = JSON.parse(e.data); if (m.id && pend.has(m.id)) { pend.get(m.id)(m); pend.delete(m.id); } });
await new Promise((r) => ws.addEventListener("open", r));
const send = (mm, p = {}) => { const i = ++id; ws.send(JSON.stringify({ id: i, method: mm, params: p })); return new Promise((r) => pend.set(i, r)); };
const ev = async (e, ap = false) => { const r = await send("Runtime.evaluate", { expression: e, returnByValue: true, awaitPromise: ap });
  if (r.result?.exceptionDetails) return "EXC: " + (r.result.exceptionDetails.exception?.description || "").slice(0,200);
  return r.result?.result?.value; };
await send("Page.enable"); await send("Runtime.enable");
await send("Page.navigate", { url: "http://localhost:5173/?seed=42&world=city" });
for (let i = 0; i < 90; i++) { await sleep(1000); if ((await ev(`(()=>{const l=document.querySelector('#scene-loader');return l?String(l.hidden):'no'})()`)) === "true") break; }
await sleep(2500);

console.log("=== 层级 / 位置 / 作用域 ===");
console.log(await ev(`(() => {
  const pick = ['.topbar','.bottom-hud','.navigation-hud','#minimap','#sensor-panels','.drive-area'];
  const o = {};
  for (const s of pick) { const el = document.querySelector(s); if (!el) { o[s] = null; continue; }
    const cs = getComputedStyle(el), r = el.getBoundingClientRect();
    o[s] = { z: cs.zIndex, pos: cs.position, disp: cs.display, bg: cs.backgroundColor,
             rect: [Math.round(r.x),Math.round(r.y),Math.round(r.width),Math.round(r.height)] }; }
  return JSON.stringify(o, null, 1);
})()`));

console.log("\n=== .navigation-hud 的子元素 ===");
console.log(await ev(`(() => {
  const h = document.querySelector('.navigation-hud');
  return JSON.stringify([...h.querySelectorAll('*')].map(el => {
    const r = el.getBoundingClientRect();
    return { tag: el.tagName.toLowerCase(), id: el.id||null, cls:(el.className||'').toString().slice(0,28),
      disp: getComputedStyle(el).display, hidden: el.hidden===true,
      rect:[Math.round(r.x),Math.round(r.y),Math.round(r.width),Math.round(r.height)],
      text:(el.innerText||'').replace(/\\s+/g,' ').trim().slice(0,36) };
  }), null, 1);
})()`));

console.log("\n=== 谁引用这些 id（删了会不会报错）===");
console.log(await ev(`JSON.stringify({
  ids: ['remaining','next-maneuver','turn-distance','turn-icon','map-toggle','minimap','map-canvas'].map(id => {
    const el = document.getElementById(id);
    return { id, exists: !!el, disp: el ? getComputedStyle(el).display : null };
  }) })`));
ws.close(); chrome.kill(); process.exit(0);