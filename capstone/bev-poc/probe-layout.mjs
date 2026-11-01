import { spawn } from "node:child_process";
const CHROME = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const PORT = 9383;
const chrome = spawn(CHROME, ["--headless=new","--enable-unsafe-swiftshader","--hide-scrollbars",
  `--remote-debugging-port=${PORT}`,"--window-size=1440,900","--force-device-scale-factor=1",
  "--user-data-dir=D:\\brilliant\\_scratch\\chrome-profile13","--no-first-run","--no-default-browser-check","about:blank"], { stdio: "ignore" });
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

console.log("视口:", await ev(`JSON.stringify({w:innerWidth,h:innerHeight})`));
console.log("\n=== 屏幕上所有固定/绝对定位的 UI 元素（按 x 排序）===");
console.log(await ev(`(() => {
  const out = [];
  for (const el of document.querySelectorAll('body *')) {
    const cs = getComputedStyle(el);
    if (cs.position !== 'fixed' && cs.position !== 'absolute') continue;
    const r = el.getBoundingClientRect();
    if (r.width < 40 || r.height < 30) continue;
    if (r.bottom < 0 || r.top > innerHeight || r.right < 0 || r.left > innerWidth) continue;
    out.push({ tag: el.tagName.toLowerCase(), id: el.id || null, cls: (el.className||'').toString().slice(0,40),
      x: Math.round(r.x), y: Math.round(r.y), w: Math.round(r.width), h: Math.round(r.height),
      side: r.x + r.width/2 > innerWidth/2 ? '右' : '左',
      text: (el.innerText||'').replace(/\\s+/g,' ').trim().slice(0,48) });
  }
  return JSON.stringify(out.sort((a,b)=>a.x-b.x), null, 1);
})()`));

console.log("\n=== 右侧区域（x>720）里的 canvas 与地图相关元素 ===");
console.log(await ev(`(() => {
  const out = [];
  for (const el of document.querySelectorAll('canvas, [id*=map], [class*=map], [id*=nav], [class*=nav]')) {
    const r = el.getBoundingClientRect();
    out.push({ tag: el.tagName.toLowerCase(), id: el.id||null, cls:(el.className||'').toString().slice(0,40),
      vis: getComputedStyle(el).display + '/' + getComputedStyle(el).visibility,
      hidden: el.hidden === true, x: Math.round(r.x), y: Math.round(r.y), w: Math.round(r.width), h: Math.round(r.height) });
  }
  return JSON.stringify(out, null, 1);
})()`));
ws.close(); chrome.kill(); process.exit(0);