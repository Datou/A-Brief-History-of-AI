import { spawn } from "node:child_process";
const CHROME = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const PORT = 9410;
const chrome = spawn(CHROME, ["--headless=new","--enable-unsafe-swiftshader","--hide-scrollbars",
  `--remote-debugging-port=${PORT}`,"--window-size=1440,900","--force-device-scale-factor=1",
  "--user-data-dir=D:\\brilliant\\_scratch\\chrome-profile27","--no-first-run","--no-default-browser-check","about:blank"], { stdio: "ignore" });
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
await sleep(3000);
console.log("=== scene.canvas 与 renderer.domElement 是不是同一个 ===");
console.log(await ev(`(async () => { const m = await import('/src/main.js'); const sc = m.scene;
  return JSON.stringify({ sameObject: sc.canvas === sc.renderer.domElement,
    sceneCanvas: { id: sc.canvas.id, attr: [sc.canvas.width, sc.canvas.height] },
    domElement: { id: sc.renderer.domElement.id, attr: [sc.renderer.domElement.width, sc.renderer.domElement.height] },
    viewport: sc.viewport, simTime: m.sim.time, paused: m.sim.paused }); })()`, true));
console.log("\n=== 手动调一次 scene.render(0.016) 之后 ===");
console.log(await ev(`(async () => { const m = await import('/src/main.js'); const sc = m.scene;
  const before = [sc.canvas.width, sc.canvas.height, sc.camera.aspect];
  sc.render(0.016);
  return JSON.stringify({ 之前: before, 之后: [sc.canvas.width, sc.canvas.height, +sc.camera.aspect.toFixed(3)],
    drawingBuffer: (()=>{const g=sc.renderer.getContext();return [g.drawingBufferWidth,g.drawingBufferHeight];})() }); })()`, true));
await sleep(1500);
console.log("\n=== 1.5s 后（主循环是否又改回去）===");
console.log(await ev(`(async () => { const m = await import('/src/main.js'); const sc = m.scene;
  const g = sc.renderer.getContext();
  return JSON.stringify({ canvasAttr: [sc.canvas.width, sc.canvas.height], drawingBuffer: [g.drawingBufferWidth, g.drawingBufferHeight], aspect: +sc.camera.aspect.toFixed(3) }); })()`, true));
ws.close(); chrome.kill(); process.exit(0);