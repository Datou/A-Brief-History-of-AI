// capture-live.mjs — 从运行中的模拟器取【实时状态】+ 截两张真实渲染帧（后视/驾驶员视角）
import { spawn } from "node:child_process";
import { writeFileSync, readFileSync, mkdirSync } from "node:fs";
const snap = JSON.parse(readFileSync("out/snapshot.json", "utf8"));
const url = `http://localhost:5173/?seed=${snap.seed}&world=${snap.worldType}`;
const CHROME = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const PORT = 9355;
const chrome = spawn(CHROME, ["--headless=new","--enable-unsafe-swiftshader","--hide-scrollbars",
  `--remote-debugging-port=${PORT}`,"--window-size=1636,912","--force-device-scale-factor=1",
  "--user-data-dir=D:\\brilliant\\_scratch\\chrome-profile4","--no-first-run","--no-default-browser-check","about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let target = null;
for (let i = 0; i < 60; i++) { try { const l = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json(); target = l.find((t) => t.type === "page"); if (target) break; } catch {} await sleep(500); }
if (!target) { console.log("CHROME 未就绪"); chrome.kill(); process.exit(1); }
const ws = new WebSocket(target.webSocketDebuggerUrl);
let id = 0; const pend = new Map();
ws.addEventListener("message", (ev) => { const m = JSON.parse(ev.data); if (m.id && pend.has(m.id)) { pend.get(m.id)(m); pend.delete(m.id); } });
await new Promise((r) => ws.addEventListener("open", r));
const send = (m2, p = {}) => { const i = ++id; ws.send(JSON.stringify({ id: i, method: m2, params: p })); return new Promise((r) => pend.set(i, r)); };
const evalJs = async (expr, awaitPromise = true) => (await send("Runtime.evaluate", { expression: expr, returnByValue: true, awaitPromise })).result?.result?.value;
await send("Page.enable"); await send("Runtime.enable");
await send("Page.navigate", { url });
for (let i = 0; i < 90; i++) { await sleep(1000); if ((await evalJs(`(()=>{const l=document.querySelector('#scene-loader');return l?String(l.hidden):'no'})()`, false)) === "true") { console.log(`加载完成 ${i + 1}s`); break; } }
console.log("让仿真跑 22 秒，等交通散开..."); await sleep(22000);
const ego = snap.ego;
console.log("传送自车到快照位姿并取实时状态...");
const stateStr = await evalJs(`(async () => {
  const m = await import('/src/main.js');
  const sim = m.sim, scene = m.scene;
  sim.player.x = ${ego.x}; sim.player.z = ${ego.z}; sim.player.heading = ${ego.heading};
  sim.player.speed = 0; sim.player.target = 0; sim.paused = false; sim.autopilot = false;
  scene.snap = true;
  await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
  const w = sim.world;
  return JSON.stringify({
    seed: w.seed, worldType: w.type, simTime: sim.time,
    ego: { x: sim.player.x, z: sim.player.z, heading: sim.player.heading, speed: sim.player.speed, width: sim.player.width, depth: sim.player.depth },
    nodes: w.nodes.map(n => ({ id: n.id, x: n.x, z: n.z, control: n.control })),
    edges: w.edges.map(e => ({ a: e.a, b: e.b, width: e.width })),
    objects: w.objects.filter(o => o.type !== "parcel" &&
      Math.hypot(o.x - sim.player.x, o.z - sim.player.z) <= 140).map(o => ({
      type: o.type, x: o.x, z: o.z, width: o.width, depth: o.depth, height: o.height,
      rotation: o.rotation, color: o.color, style: o.style, kind: o.kind, nodeId: o.nodeId })),
    parcels: w.objects.filter(o => o.type === "parcel" &&
      Math.hypot(o.x - sim.player.x, o.z - sim.player.z) <= 140).map(o => ({ x: o.x, z: o.z, width: o.width, depth: o.depth, park: o.park })),
    traffic: sim.traffic.filter(v => Math.hypot(v.x - sim.player.x, v.z - sim.player.z) <= 95).map(v => ({
      id: v.id, type: v.type, x: v.x, z: v.z, heading: v.heading, speed: v.speed, width: v.width, depth: v.depth, color: v.color })),
    pedestrians: sim.pedestrians.filter(v => Math.hypot(v.x - sim.player.x, v.z - sim.player.z) <= 95).map(v => ({
      id: v.id, x: v.x, z: v.z, heading: v.heading, width: v.width, depth: v.depth, crossing: !!v.crossing, walking: !!v.walking, color: v.color })),
  });
})()`);
if (!stateStr) { console.log("状态提取失败"); }
else {
  const st = JSON.parse(stateStr);
  writeFileSync("out/live-state.json", JSON.stringify(st));
  console.log(`  实时状态: 车 ${st.traffic.length} 行人 ${st.pedestrians.length} 物体 ${st.objects.length} 时间 ${st.simTime.toFixed(1)}s`);
  const camName = await evalJs(`(()=>{const e=document.querySelector('#camera-name');return e?e.textContent:'?'})()`, false);
  console.log(`  当前视角: ${camName}`);
}
// 截面板 1（当前视角）
const rectStr = await evalJs(`(()=>{const c=document.querySelector('#world-canvas');const r=c.getBoundingClientRect();return JSON.stringify({x:r.x,y:r.y,w:r.width,h:r.height})})()`, false);
const rect = JSON.parse(rectStr);
await sleep(2000);
let shot = await send("Page.captureScreenshot", { format: "png", clip: { x: rect.x, y: rect.y, width: rect.w, height: rect.h, scale: 1 } });
writeFileSync("out/p1-simulator.png", Buffer.from(shot.result.data, "base64"));
console.log(`  面板1（后视视角）已截: ${(Buffer.from(shot.result.data,"base64").length/1024).toFixed(0)} KB`);
// 切到驾驶员视角 -> 截面板 2
await evalJs(`(()=>{const b=document.querySelector('#camera');if(b) b.click();return 'clicked'})()`, false);
await sleep(2500);
const camName2 = await evalJs(`(()=>{const e=document.querySelector('#camera-name');return e?e.textContent:'?'})()`, false);
shot = await send("Page.captureScreenshot", { format: "png", clip: { x: rect.x, y: rect.y, width: rect.w, height: rect.h, scale: 1 } });
writeFileSync("out/p2-driver.png", Buffer.from(shot.result.data, "base64"));
console.log(`  面板2（${camName2} 视角）已截: ${(Buffer.from(shot.result.data,"base64").length/1024).toFixed(0)} KB`);
ws.close(); chrome.kill(); process.exit(0);