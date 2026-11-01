import { spawn } from "node:child_process";
const CHROME = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const PORT = 9472;
const chrome = spawn(CHROME, ["--headless=new","--enable-unsafe-swiftshader","--hide-scrollbars",
  `--remote-debugging-port=${PORT}`,"--window-size=1440,900","--force-device-scale-factor=1",
  "--user-data-dir=D:\\brilliant\\_scratch\\chrome-profile46","--no-first-run","--no-default-browser-check","about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let t = null;
for (let i = 0; i < 60; i++) { try { const l = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json(); t = l.find((x) => x.type === "page"); if (t) break; } catch {} await sleep(500); }
const ws = new WebSocket(t.webSocketDebuggerUrl);
let id = 0; const pend = new Map();
ws.addEventListener("message", (e) => { const m = JSON.parse(e.data); if (m.id && pend.has(m.id)) { pend.get(m.id)(m); pend.delete(m.id); } });
await new Promise((r) => ws.addEventListener("open", r));
const send = (mm, p = {}) => { const i = ++id; ws.send(JSON.stringify({ id: i, method: mm, params: p })); return new Promise((r) => pend.set(i, r)); };
const ev = async (e, ap = false) => { const r = await send("Runtime.evaluate", { expression: e, returnByValue: true, awaitPromise: ap });
  if (r.result?.exceptionDetails) return "EXC: " + (r.result.exceptionDetails.exception?.description||"").slice(0,250);
  return r.result?.result?.value; };
const hist = `(() => {
  const c = document.querySelectorAll('#sensor-panels canvas')[3];
  const W = c.width, H = c.height;
  const d = c.getContext('2d').getImageData(0,0,W,H).data;
  const rows = [];
  for (let y = 0; y < H; y++) {
    let n = 0;
    for (let x = 0; x < W; x++) { const k = (y*W+x)*4;
      if (!(d[k]===11 && d[k+1]===16 && d[k+2]===32)) n++; }
    rows.push(n);
  }
  // 找最密的一段
  let best = 0, bestY = 0;
  for (let y = 0; y < H; y++) if (rows[y] > best) { best = rows[y]; bestY = y; }
  const full = rows.map((n, y) => [y, n]).filter(([, n]) => n > W * 0.95);
  return JSON.stringify({ H, centerY: H/2, peakRow: bestY, peakCount: best, rowWidth: W,
    saturatedRows: full.length, saturatedRange: full.length ? [full[0][0], full[full.length-1][0]] : null,
    // 采样若干行，看分布形态
    sample: [10,30,50,70,84,86,88,92,96,100,105,110,115,120,130,150].map(y => [y, rows[y]]) });
})()`;
await send("Page.enable"); await send("Runtime.enable");
await send("Page.navigate", { url: "http://localhost:5173/?seed=42&world=city" });
for (let i = 0; i < 90; i++) { await sleep(1000); if ((await ev(`(()=>{const l=document.querySelector('#scene-loader');return l?String(l.hidden):'no'})()`)) === "true") break; }
await sleep(6000);
await ev(`window.__sensorPanels.setLidarNoise(false); window.__sensorPanels.setLidarSpeed(0)`);
await sleep(2000);
const a = JSON.parse(await ev(hist));
console.log("=== 理想传感器：每行已绘制像素数 ===");
console.log(`  面板 ${a.rowWidth}x${a.H}，垂直中心 y=${a.centerY}`);
console.log(`  最密行 y=${a.peakRow}（${a.peakCount}/${a.rowWidth} px 打满）  饱和行(${'>'}95%) 共 ${a.saturatedRows} 行，位于 y=${JSON.stringify(a.saturatedRange)}`);
console.log("  抽样行:", a.sample.map(([y,n]) => `${y}:${n}`).join("  "));
await ev(`window.__sensorPanels.setLidarNoise(true)`);
await sleep(2500);
const b = JSON.parse(await ev(hist));
console.log("\n=== 开噪声后（真实传感器会有丢点/起伏）===");
console.log(`  最密行 y=${b.peakRow}（${b.peakCount}/${b.rowWidth} px）  饱和行共 ${b.saturatedRows} 行，位于 y=${JSON.stringify(b.saturatedRange)}`);
console.log("  抽样行:", b.sample.map(([y,n]) => `${y}:${n}`).join("  "));
console.log(`\n  饱和行数 ${a.saturatedRows} -> ${b.saturatedRows}（噪声把"完美实心带"打碎了）`);
await ev(`window.__sensorPanels.setLidarNoise(false)`);
ws.close(); chrome.kill(); process.exit(0);