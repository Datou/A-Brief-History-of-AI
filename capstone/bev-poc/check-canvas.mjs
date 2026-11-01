import { spawn } from "node:child_process";
import { writeFileSync } from "node:fs";
const CHROME = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const PORT = 9408;
const chrome = spawn(CHROME, ["--headless=new","--enable-unsafe-swiftshader","--hide-scrollbars",
  `--remote-debugging-port=${PORT}`,"--window-size=1440,900","--force-device-scale-factor=1",
  "--user-data-dir=D:\\brilliant\\_scratch\\chrome-profile26","--no-first-run","--no-default-browser-check","about:blank"], { stdio: "ignore" });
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
console.log("=== 画布尺寸真相 ===");
console.log(await ev(`(async () => { const m = await import('/src/main.js'); const r = m.scene.renderer, gl = r.getContext();
  const wc = document.getElementById('world-canvas');
  return JSON.stringify({ rendererDomElement: { id: r.domElement.id || '(无 id)', attr: [r.domElement.width, r.domElement.height],
      css: [r.domElement.clientWidth, r.domElement.clientHeight] },
    worldCanvas: { attr: [wc.width, wc.height], css: [wc.clientWidth, wc.clientHeight] },
    drawingBuffer: [gl.drawingBufferWidth, gl.drawingBufferHeight], pixelRatio: r.getPixelRatio(),
    sceneViewport: m.scene.viewport }, null, 1); })()`, true));
console.log("\n=== 面板帧统计（含 tCam，看 GPU pass 的成本）===");
console.log(await ev(`JSON.stringify(window.__sensorPanels.stats())`));
await sleep(2500);
console.log("2.5s 后:", await ev(`JSON.stringify(window.__sensorPanels.stats())`));
const s = await send("Page.captureScreenshot", { format: "png" });
writeFileSync("out/after-color-fix.png", Buffer.from(s.result.data, "base64"));
console.log("\n截图: out/after-color-fix.png", (Buffer.from(s.result.data,"base64").length/1024).toFixed(0), "KB");
ws.close(); chrome.kill(); process.exit(0);