// capture-sim.mjs — 用 CDP 让模拟器传送到快照位姿，然后只截 3D 画布
// 面板 1 必须是模拟器渲染器自己出的帧，不能用光线投射代替。
import { spawn } from "node:child_process";
import { writeFileSync, readFileSync, mkdirSync } from "node:fs";

const snap = JSON.parse(readFileSync("out/snapshot.json", "utf8"));
const url = `http://localhost:5173/?seed=${snap.seed}&world=${snap.worldType}`;
const out = process.argv[2] || "out/p1-simulator.png";
const CHROME = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const PORT = 9344;
const chrome = spawn(CHROME, ["--headless=new","--enable-unsafe-swiftshader","--hide-scrollbars",
  `--remote-debugging-port=${PORT}`,"--window-size=1636,912","--force-device-scale-factor=1",
  "--user-data-dir=D:\\brilliant\\_scratch\\chrome-profile3","--no-first-run","--no-default-browser-check","about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let target = null;
for (let i = 0; i < 60; i++) { try { const l = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json(); target = l.find((t) => t.type === "page"); if (target) break; } catch {} await sleep(500); }
if (!target) { console.log("CHROME 未就绪"); chrome.kill(); process.exit(1); }
const ws = new WebSocket(target.webSocketDebuggerUrl);
let id = 0; const pend = new Map();
ws.addEventListener("message", (ev) => { const m = JSON.parse(ev.data); if (m.id && pend.has(m.id)) { pend.get(m.id)(m); pend.delete(m.id); } });
await new Promise((r) => ws.addEventListener("open", r));
const send = (method, params = {}) => { const i = ++id; ws.send(JSON.stringify({ id: i, method, params })); return new Promise((r) => pend.set(i, r)); };
await send("Page.enable"); await send("Runtime.enable");
console.log("导航:", url);
await send("Page.navigate", { url });
// 等页面就绪
for (let i = 0; i < 90; i++) {
  await sleep(1000);
  const r = await send("Runtime.evaluate", { expression: `(()=>{const l=document.querySelector('#scene-loader');return l?String(l.hidden):'no'})( )`, returnByValue: true });
  if (r.result?.result?.value === "true") { console.log(`  加载完成（${i + 1}s）`); break; }
}
// 传送到快照位姿
const ego = snap.ego;
const expr = `(async () => {
  const m = await import('/src/main.js');
  const sim = m.sim, scene = m.scene;
  sim.player.x = ${ego.x}; sim.player.z = ${ego.z}; sim.player.heading = ${ego.heading};
  sim.player.speed = 0; sim.player.target = 0; sim.player.steering = 0;
  sim.paused = false; sim.autopilot = false;
  scene.snap = true;                                  // 强制相机立刻跟随，不要平滑飞行
  await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
  const c = document.querySelector('#world-canvas');
  const r2 = c.getBoundingClientRect();
  return JSON.stringify({ x: r2.x, y: r2.y, w: r2.width, h: r2.height, canvasW: c.width, canvasH: c.height });
})()`;
const rr = await send("Runtime.evaluate", { expression: expr, returnByValue: true, awaitPromise: true });
console.log("  位姿已传送:", rr.result?.result?.value);
let rect = null;
try { rect = JSON.parse(rr.result.result.value); } catch {}
await sleep(2500);                                     // 让渲染稳定
const shot = await send("Page.captureScreenshot", {
  format: "png",
  clip: rect ? { x: rect.x, y: rect.y, width: rect.w, height: rect.h, scale: 1 } : undefined,
});
if (!shot.result?.data) { console.log("截图失败"); } else {
  mkdirSync("out", { recursive: true });
  writeFileSync(out, Buffer.from(shot.result.data, "base64"));
  console.log(`  写出 ${out}（${(Buffer.from(shot.result.data, "base64").length / 1024).toFixed(0)} KB）`);
}
ws.close(); chrome.kill(); process.exit(0);