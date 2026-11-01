import { spawn } from "node:child_process";
import { writeFileSync } from "node:fs";
const CHROME = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const PORT = 9406;
const chrome = spawn(CHROME, ["--headless=new","--enable-unsafe-swiftshader","--hide-scrollbars",
  `--remote-debugging-port=${PORT}`,"--window-size=1440,900","--force-device-scale-factor=1",
  "--user-data-dir=D:\\brilliant\\_scratch\\chrome-profile25","--no-first-run","--no-default-browser-check","about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let t = null;
for (let i = 0; i < 60; i++) { try { const l = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json(); t = l.find((x) => x.type === "page"); if (t) break; } catch {} await sleep(500); }
const ws = new WebSocket(t.webSocketDebuggerUrl);
let id = 0; const pend = new Map(); const logs = [];
ws.addEventListener("message", (e) => { const m = JSON.parse(e.data);
  if (m.id && pend.has(m.id)) { pend.get(m.id)(m); pend.delete(m.id); return; }
  if (m.method === "Runtime.exceptionThrown") logs.push("[异常] " + (m.params.exceptionDetails?.exception?.description||"").slice(0,180));
  if (m.method === "Runtime.consoleAPICalled") logs.push("["+m.params.type+"] " + m.params.args.map(a=>a.value??a.description??"").join(" ").slice(0,160)); });
await new Promise((r) => ws.addEventListener("open", r));
const send = (mm, p = {}) => { const i = ++id; ws.send(JSON.stringify({ id: i, method: mm, params: p })); return new Promise((r) => pend.set(i, r)); };
const ev = async (e, ap = false) => { const r = await send("Runtime.evaluate", { expression: e, returnByValue: true, awaitPromise: ap });
  if (r.result?.exceptionDetails) return "EXC: " + (r.result.exceptionDetails.exception?.description||"").slice(0,250);
  return r.result?.result?.value; };
await send("Page.enable"); await send("Runtime.enable");
await send("Page.navigate", { url: "http://localhost:5173/?seed=42&world=city" });
for (let i = 0; i < 90; i++) { await sleep(1000); if ((await ev(`(()=>{const l=document.querySelector('#scene-loader');return l?String(l.hidden):'no'})()`)) === "true") { console.log(`场景加载完成 ${i+1}s`); break; } }
await sleep(3500);

console.log("\n=== 0. 画布身份（上一轮参考值 300x150 很可疑）===");
console.log(await ev(`(async () => { const m = await import('/src/main.js'); const r = m.scene.renderer;
  const gl = r.getContext(); const wc = document.getElementById('world-canvas');
  return JSON.stringify({ renderer_domElement: { id: r.domElement.id, w: r.domElement.width, h: r.domElement.height,
      client: [r.domElement.clientWidth, r.domElement.clientHeight] },
    world_canvas: { w: wc.width, h: wc.height, client: [wc.clientWidth, wc.clientHeight] },
    drawingBuffer: [gl.drawingBufferWidth, gl.drawingBufferHeight],
    getSize: (()=>{const v={x:0,y:0}; r.getSize(v); return [v.x,v.y];})(), pixelRatio: r.getPixelRatio(),
    viewport: m.scene.viewport }); })()`, true));

console.log("\n=== 1. 相机面板（GPU 转换 pass） vs 模拟器画布（three 自己的 ACES+sRGB）===");
console.log(await ev(`(async () => {
  const m = await import('/src/main.js');
  const sc = m.scene, sim = m.sim, r = sc.renderer, gl = r.getContext();
  const p = sim.player, ud = (sc.player && sc.player.userData) || {};
  // 与 driverCam 完全同参（含 320/180 的宽高比），这样两张图逐像素对应
  const cam = new sc.camera.constructor(sc.camera.fov || 52, 320/180, 0.1, 320);
  const eyeH = ud.eyeHeight || 1.27, fwd = ud.eyeForward ?? 0.15;
  const sn = Math.sin(p.heading), cs = Math.cos(p.heading);
  cam.position.set(p.x + sn*fwd - cs*0.3, eyeH, p.z - cs*fwd - sn*0.3);
  cam.lookAt(p.x + sn*25, eyeH, p.z - cs*25);
  cam.updateMatrixWorld(true); cam.updateProjectionMatrix();
  const W = gl.drawingBufferWidth, H = gl.drawingBufferHeight;
  const prev = r.getRenderTarget();
  r.setRenderTarget(null); r.render(sc.scene, cam);
  const ref = new Uint8Array(W*H*4);
  gl.readPixels(0, 0, W, H, gl.RGBA, gl.UNSIGNED_BYTE, ref);   // 自下而上
  r.setRenderTarget(prev);
  // 面板画布（300x168，内容为 320x180 的 RT 翻转后缩放）
  const pc = document.querySelectorAll('#sensor-panels canvas')[2];
  const d = pc.getContext('2d').getImageData(0,0,pc.width,pc.height).data;
  const lum = (arr, stride, i0, step) => { const a=[]; for(let i=i0;i<arr.length;i+=stride*step) a.push(0.2126*arr[i]+0.7152*arr[i+1]+0.0722*arr[i+2]); return a; };
  const rl = lum(ref, 4, 0, 17), pl = lum(d, 4, 0, 17);
  const stat = (a) => { const s=[...a].sort((x,y)=>x-y); const q=(f)=>s[Math.floor(f*(s.length-1))];
    return { mean:+(s.reduce((p,v)=>p+v,0)/s.length).toFixed(1), p05:+q(0.05).toFixed(0), p50:+q(0.5).toFixed(0), p95:+q(0.95).toFixed(0), dark_pct:+(100*s.filter(v=>v<20).length/s.length).toFixed(1) }; };
  // 逐点对应比较：面板像素 (x,y) -> RT (x*320/300, 179 - y*180/168) -> 画布像素
  let n=0, sum=0, mx=0, samples=[];
  for (let y=2;y<pc.height-2;y+=3) for (let x=2;x<pc.width-2;x+=3) {
    const rtx = Math.round(x * 320 / pc.width), rty = 179 - Math.round(y * 180 / pc.height);
    const cxp = Math.min(W-1, Math.round(rtx * W / 320)), cyp = Math.min(H-1, Math.round(rty * H / 180));
    const pk = (y*pc.width+x)*4, ck = (cyp*W+cxp)*4;
    const l1 = 0.2126*d[pk]+0.7152*d[pk+1]+0.0722*d[pk+2];
    const l2 = 0.2126*ref[ck]+0.7152*ref[ck+1]+0.0722*ref[ck+2];
    sum += Math.abs(l1-l2); if (Math.abs(l1-l2)>mx) mx=Math.abs(l1-l2); n++;
    if (samples.length<5) samples.push([x,y,Math.round(l1),Math.round(l2)]);
  }
  return JSON.stringify({
    模拟器画布_参考: stat(rl),
    相机面板_实际: stat(pl),
    逐点比较: { 采样点: n, 平均亮度差: +(sum/n).toFixed(2), 最大亮度差: +mx.toFixed(0), 样例_面板vs参考: samples },
    渲染器: { outputColorSpace: r.outputColorSpace, toneMapping: r.toneMapping, exposure: r.toneMappingExposure } }, null, 1);
})()`, true));
console.log("\n异常/日志:", logs.length ? logs.slice(0,6).join(" | ") : "无");
ws.close(); chrome.kill(); process.exit(0);