import { spawn } from "node:child_process";
import { writeFileSync } from "node:fs";
import { decodePNG } from "./pngstats.mjs";
const CHROME = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const PORT = 9390;
const chrome = spawn(CHROME, ["--headless=new","--enable-unsafe-swiftshader","--hide-scrollbars",
  `--remote-debugging-port=${PORT}`,"--window-size=1440,900","--force-device-scale-factor=1",
  "--user-data-dir=D:\\brilliant\\_scratch\\chrome-profile17","--no-first-run","--no-default-browser-check","about:blank"], { stdio: "ignore" });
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
console.log("仿真是否静止:", await ev(`(async()=>{const m=await import('/src/main.js');return JSON.stringify({time:m.sim.time,speed:m.sim.player.speed})})()`, true));
await ev(`document.getElementById('sensor-panels').style.display='none'`);   // 关掉我的面板，避免干扰
await sleep(600);

// A: 恢复平台导航 HUD
await ev(`document.querySelector('.navigation-hud').style.display=''`);
await sleep(500);
const a = await send("Page.captureScreenshot", { format: "png" });
writeFileSync("out/ab-hud-on.png", Buffer.from(a.result.data, "base64"));
// B: 隐藏
await ev(`document.querySelector('.navigation-hud').style.display='none'`);
await sleep(500);
const b = await send("Page.captureScreenshot", { format: "png" });
writeFileSync("out/ab-hud-off.png", Buffer.from(b.result.data, "base64"));

const A = decodePNG("out/ab-hud-on.png"), B = decodePNG("out/ab-hud-off.png");
const da = A.data || A.pixels || A.rgba, db = B.data || B.pixels || B.rgba;
const W = 1414, H = 800;
let diff = 0, minX = 1e9, maxX = -1, minY = 1e9, maxY = -1;
for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
  const k = (y * W + x) * 4;
  if (Math.abs(da[k]-db[k]) + Math.abs(da[k+1]-db[k+1]) + Math.abs(da[k+2]-db[k+2]) > 12) {
    diff++; if (x<minX)minX=x; if (x>maxX)maxX=x; if (y<minY)minY=y; if (y>maxY)maxY=y; }
}
console.log("\n=== A/B 差集（只切 HUD 显隐，其他都不动）===");
console.log(JSON.stringify({ changedPixels: diff, changedPct: +(100*diff/(W*H)).toFixed(2),
  changedBBox: [minX, minY, maxX, maxY], changedBBoxSize: [maxX-minX+1, maxY-minY+1],
  navHudRect: [1163, 22, 224, 257], navHudBottomRight: [1163+224-1, 22+257-1],
  coveredByBBox: minX<=1163 && minY<=22 && maxX>=1386 && maxY>=278 ? "是，差集完整包含导航 HUD 矩形" : "否" }, null, 1));
ws.close(); chrome.kill(); process.exit(0);