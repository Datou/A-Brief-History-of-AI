import { spawn } from "node:child_process";
const CHROME = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const PORT = 9381;
const chrome = spawn(CHROME, ["--headless=new","--enable-unsafe-swiftshader","--hide-scrollbars",
  `--remote-debugging-port=${PORT}`,"--window-size=1440,900","--force-device-scale-factor=1",
  "--user-data-dir=D:\\brilliant\\_scratch\\chrome-profile12","--no-first-run","--no-default-browser-check","about:blank"], { stdio: "ignore" });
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

// A) navi 面板调色板：确认没有邻车灰点 #81858d / 摩托红 #e82127
console.log("【A】navi 面板颜色清单（是否残留车辆标记）");
console.log(await ev(`(() => {
  const c = document.querySelectorAll('#sensor-panels canvas')[0];
  const d = c.getContext('2d').getImageData(0,0,c.width,c.height).data;
  const cnt = {};
  for (let k=0;k<d.length;k+=4){ const key=d[k]+','+d[k+1]+','+d[k+2]; cnt[key]=(cnt[key]||0)+1; }
  const list = Object.entries(cnt).sort((a,b)=>b[1]-a[1]);
  const exact = (t) => {
    const [r,g,b] = t.split(',').map(Number);
    let n=0; for(let k=0;k<d.length;k+=4) if(Math.abs(d[k]-r)<=6&&Math.abs(d[k+1]-g)<=6&&Math.abs(d[k+2]-b)<=6) n++;
    return n; };
  return JSON.stringify({
    colors: list.length,
    top8: list.slice(0,8),
    carGray_81858d: exact('129,133,141'),   // 平台小地图里的邻车灰
    motoRed_e82127: exact('232,33,39'),     // 摩托红
    trafficOnMap: 0,
    carsInWorld: null });
})()`));

// B) 仿真是不是真的在跑 / 谁在驱动
console.log("\n【B】仿真状态");
console.log(await ev(`(async () => {
  const m = await import('/src/main.js'); const sim = m.sim, sc = m.scene;
  const v = sim.player;
  return JSON.stringify({
    time: +sim.time.toFixed(2), speed_ms: +(v.speed||0).toFixed(3), s: +(v.s||0).toFixed(2),
    x: +v.x.toFixed(1), z: +v.z.toFixed(1), heading: +v.heading.toFixed(3),
    traffic: sim.traffic.length, trafficMoving: sim.traffic.filter(c=>Math.abs(c.speed||0)>0.5).length,
    hasLastPlan: !!sim.lastPlan, planVectors: sim.lastPlan ? (sim.lastPlan.vectors||[]).length : null,
    answeredPlan: !!(sc.vectors && sc.vectors.answeredPlan),
    crash: !!sim.crash, jиевKeys: Object.keys(sim).filter(k=>/pause|play|start|run|hold|drive|auto/i.test(k)),
    plannerKeys: Object.keys(sim).filter(k=>/plan|jev|brain|policy|auto|model/i.test(k)) });
})()`, true));

// C) 手动推一把：让车动起来，看导航面板是否更新（已走/剩余分段 + 距离递减）
console.log("\n【C】强制前进 120 m 后 navi 是否更新");
const before = await ev(`(()=>{const d=document.querySelectorAll('#sensor-panels canvas')[0].__dbg;return JSON.stringify(d)})()`);
await ev(`(async () => { const m = await import('/src/main.js'); const v = m.sim.player;
  v.s = 120; const q = v.route.points.find(p => p.s >= 120); v.x = q.x; v.z = q.z; m.scene.snap = true; return 'ok'; })()`, true);
await sleep(1500);
const after = await ev(`(()=>{const c=document.querySelectorAll('#sensor-panels canvas')[0];
  const d=c.__dbg; const dd=c.getContext('2d').getImageData(0,0,c.width,c.height).data;
  let gray=0,blue=0; for(let k=0;k<dd.length;k+=4){const r=dd[k],g=dd[k+1],b=dd[k+2];
    if(Math.abs(r-0xb9)<=10&&Math.abs(g-0xc0)<=10&&Math.abs(b-0xcb)<=10) gray++;
    if(Math.abs(r-0x3e)<=24&&Math.abs(g-0x6a)<=24&&Math.abs(b-0xe1)<=24) blue++;}
  return JSON.stringify({dbg:d, consumedGrayPx:gray, remainingBluePx:blue})})()`);
console.log("前进前:", before);
console.log("前进后:", after);
ws.close(); chrome.kill(); process.exit(0);