import { spawn } from "node:child_process";
const CHROME = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const PORT = 9393;
const chrome = spawn(CHROME, ["--headless=new","--enable-unsafe-swiftshader","--hide-scrollbars",
  `--remote-debugging-port=${PORT}`,"--window-size=1440,900","--force-device-scale-factor=1",
  "--user-data-dir=D:\\brilliant\\_scratch\\chrome-profile19","--no-first-run","--no-default-browser-check","about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let t = null;
for (let i = 0; i < 60; i++) { try { const l = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json(); t = l.find((x) => x.type === "page"); if (t) break; } catch {} await sleep(500); }
const ws = new WebSocket(t.webSocketDebuggerUrl);
let id = 0; const pend = new Map();
ws.addEventListener("message", (e) => { const m = JSON.parse(e.data); if (m.id && pend.has(m.id)) { pend.get(m.id)(m); pend.delete(m.id); } });
await new Promise((r) => ws.addEventListener("open", r));
const send = (mm, p = {}) => { const i = ++id; ws.send(JSON.stringify({ id: i, method: mm, params: p })); return new Promise((r) => pend.set(i, r)); };
const ev = async (e, ap = false) => { const r = await send("Runtime.evaluate", { expression: e, returnByValue: true, awaitPromise: ap });
  if (r.result?.exceptionDetails) return "EXC: " + (r.result.exceptionDetails.exception?.description||"").slice(0,200);
  return r.result?.result?.value; };
await send("Page.enable"); await send("Runtime.enable");
await send("Page.navigate", { url: "http://localhost:5173/?seed=42&world=city" });
for (let i = 0; i < 90; i++) { await sleep(1000); if ((await ev(`(()=>{const l=document.querySelector('#scene-loader');return l?String(l.hidden):'no'})()`)) === "true") break; }
await sleep(2500);

const hit = (x, y) => `(()=>{const e=document.elementFromPoint(${x},${y});return e? (e.tagName.toLowerCase()+(e.id?'#'+e.id:'')+(e.className?'.'+String(e.className).split(' ')[0]:'')) : 'null'})()`;
const pts = { "导航卡片(转弯提示)": [1270,55], "地图画布中心": [1297,190], "地图下沿": [1297,270], "地图开关按钮": [1366,50] };

const before = {}; for (const [k,[x,y]] of Object.entries(pts)) before[k] = await ev(hit(x,y));
await ev(`document.querySelector('.navigation-hud').style.display='none'`);
await sleep(300);
const after = {}; for (const [k,[x,y]] of Object.entries(pts)) after[k] = await ev(hit(x,y));

console.log("=== 命中测试（右侧导航 HUD 上的点，谁是这一像素最上层元素）===");
for (const k of Object.keys(pts)) console.log(`  ${k.padEnd(18)} 隐藏前: ${String(before[k]).padEnd(28)} 隐藏后: ${after[k]}`);

console.log("\n=== 我的 4 个面板：几何 + 标签 ===");
console.log(await ev(`(() => {
  const sp=document.getElementById('sensor-panels'), bar=document.querySelector('.topbar');
  const cs=getComputedStyle(sp), r=sp.getBoundingClientRect(), br=bar.getBoundingClientRect();
  const names=['navi','bev','cam','lidar'], kids=[...sp.children];
  const info = kids.map((c,i)=>{const cr=c.getBoundingClientRect();
    return { label:names[i], screenRect:[Math.round(cr.x),Math.round(cr.y),Math.round(cr.width),Math.round(cr.height)],
             buf:[c.width,c.height], hasDbg: !!c.__dbg };
  });
  // topbar 全面宽命中测试：左端、中段、右端
  const hits=[40,120,200,340].map(x=>{const e=document.elementFromPoint(x,45);return x+':'+(e?e.tagName.toLowerCase()+(e.id?'#'+e.id:''):'null');});
  return JSON.stringify({ stackRect:[Math.round(r.x),Math.round(r.y),Math.round(r.width),Math.round(r.height)],
    scale: sp.dataset.scale, transform: cs.transform, topbarBottom: Math.round(br.bottom),
    gapToTopbar: Math.round(r.top-br.bottom), overlap: r.top < br.bottom,
    topbarHitTests: hits, panels: info }, null, 1);
})()`));

console.log("\n=== 世界画布是否被遮挡/改尺寸 ===");
console.log(await ev(`(() => { const c=document.getElementById('world-canvas'), r=c.getBoundingClientRect();
  return JSON.stringify({ rect:[Math.round(r.x),Math.round(r.y),Math.round(r.width),Math.round(r.height)],
    buf:[c.width,c.height], dpr: devicePixelRatio, viewport:[innerWidth,innerHeight] }); })()`));
ws.close(); chrome.kill(); process.exit(0);