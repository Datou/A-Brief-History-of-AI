import { spawn } from "node:child_process";
import { writeFileSync } from "node:fs";
const CHROME = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const PORT = 9404;
const chrome = spawn(CHROME, ["--headless=new","--enable-unsafe-swiftshader","--hide-scrollbars",
  `--remote-debugging-port=${PORT}`,"--window-size=1440,900","--force-device-scale-factor=1",
  "--user-data-dir=D:\\brilliant\\_scratch\\chrome-profile24","--no-first-run","--no-default-browser-check","about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let t = null;
for (let i = 0; i < 60; i++) { try { const l = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json(); t = l.find((x) => x.type === "page"); if (t) break; } catch {} await sleep(500); }
const ws = new WebSocket(t.webSocketDebuggerUrl);
let id = 0; const pend = new Map(); const logs = [];
ws.addEventListener("message", (e) => { const m = JSON.parse(e.data);
  if (m.id && pend.has(m.id)) { pend.get(m.id)(m); pend.delete(m.id); return; }
  if (m.method === "Runtime.exceptionThrown") logs.push("[异常] " + (m.params.exceptionDetails?.exception?.description||"").slice(0,180)); });
await new Promise((r) => ws.addEventListener("open", r));
const send = (mm, p = {}) => { const i = ++id; ws.send(JSON.stringify({ id: i, method: mm, params: p })); return new Promise((r) => pend.set(i, r)); };
const ev = async (e, ap = false) => { const r = await send("Runtime.evaluate", { expression: e, returnByValue: true, awaitPromise: ap });
  if (r.result?.exceptionDetails) return "EXC: " + (r.result.exceptionDetails.exception?.description||"").slice(0,250);
  return r.result?.result?.value; };
await send("Page.enable"); await send("Runtime.enable");
await send("Page.navigate", { url: "http://localhost:5173/?seed=42&world=city" });
for (let i = 0; i < 90; i++) { await sleep(1000); if ((await ev(`(()=>{const l=document.querySelector('#scene-loader');return l?String(l.hidden):'no'})()`)) === "true") { console.log(`场景加载完成 ${i+1}s`); break; } }
await sleep(3000);

console.log("\n=== 面板（实际 toDisplay 路径） vs 模拟器画布（ACES+sRGB 参考） ===");
console.log(await ev(`(async () => {
  const m = await import('/src/main.js');
  const sc = m.scene, sim = m.sim, r = sc.renderer;
  // 参考：用模拟器自己的相机类，构造与 driverCam 相同位姿的相机，画到画布
  const p = sim.player, ud = (sc.player && sc.player.userData) || {};
  const cam = new sc.camera.constructor(sc.camera.fov || 52, r.domElement.width / r.domElement.height, 0.1, 320);
  const eyeH = ud.eyeHeight || 1.27, fwd = ud.eyeForward ?? 0.15;
  const sn = Math.sin(p.heading), cs = Math.cos(p.heading);
  cam.position.set(p.x + sn*fwd - cs*0.3, eyeH, p.z - cs*fwd - sn*0.3);
  cam.lookAt(p.x + sn*25, eyeH, p.z - cs*25);
  cam.updateMatrixWorld(true); cam.updateProjectionMatrix();
  const gl = r.getContext(), W = r.domElement.width, H = r.domElement.height;
  const prev = r.getRenderTarget();
  r.setRenderTarget(null); r.render(sc.scene, cam);
  const ref = new Uint8Array(W*H*4);
  gl.readPixels(0, 0, W, H, gl.RGBA, gl.UNSIGNED_BYTE, ref);
  r.setRenderTarget(prev);
  // 降采样到 300x168 做统计
  const bw = r.domElement.width/300, bh = r.domElement.height/168, refL = [];
  for (let y=0;y<168;y++) for (let x=0;x<300;x++){
    let s=0,n=0;
    for(let yy=Math.floor(y*bh); yy<Math.floor((y+1)*bh); yy++) for(let xx=Math.floor(x*bw); xx<Math.floor((x+1)*bw); xx++){
      const k=(yy*W+xx)*4; s+=0.2126*ref[k]+0.7152*ref[k+1]+0.0722*ref[k+2]; n++; }
    refL.push(s/n);
  }
  // 面板：实际画布像素
  const camCanvas = document.querySelectorAll('#sensor-panels canvas')[2];
  const d = camCanvas.getContext('2d').getImageData(0,0,camCanvas.width,camCanvas.height).data;
  const panL = [];
  for (let y=0;y<camCanvas.height;y++) for (let x=0;x<camCanvas.width;x++){const k=(y*camCanvas.width+x)*4;
    panL.push(0.2126*d[k]+0.7152*d[k+1]+0.0722*d[k+2]); }
  const stat = (a) => { const s=[...a].sort((x,y)=>x-y); const q=(f)=>s[Math.floor(f*(s.length-1))];
    return { mean:+(s.reduce((p,v)=>p+v,0)/s.length).toFixed(1), p05:+q(0.05).toFixed(0), p25:+q(0.25).toFixed(0), p50:+q(0.5).toFixed(0), p75:+q(0.75).toFixed(0), p95:+q(0.95).toFixed(0), dark_pct:+(100*s.filter(v=>v<20).length/s.length).toFixed(1) }; };
  // 补偿函数耗时
  const t0 = performance.now(); const tmp = new Uint8Array(320*180*4); for(let i=0;i<tmp.length;i++) tmp[i]=i&255;
  const AIN=[0.59719,0.35458,0.04823,0.07600,0.90834,0.01566,0.02840,0.13383,0.83777];
  const AOUT=[1.60475,-0.53108,-0.07367,-0.10208,1.10813,-0.00605,-0.00327,-0.07276,1.07602];
  const rrt=v=>{const a=v*(v+0.0245786)-0.000090537,b=v*(0.983729*v+0.432951)+0.238081;return a/b;};
  const c01=v=>v<0?0:v>1?1:v; const sb=v=>{const c=c01(v);return Math.round(255*(c<=0.0031308?c*12.92:Math.pow(c,0.41666)*1.055-0.055));};
  const e=(r.toneMappingExposure??0.95)/0.6;
  for(let i=0;i<tmp.length;i+=4){const r0=(tmp[i]/255)*e,g0=(tmp[i+1]/255)*e,b0=(tmp[i+2]/255)*e;
    let R=AIN[0]*r0+AIN[1]*g0+AIN[2]*b0,G=AIN[3]*r0+AIN[4]*g0+AIN[5]*b0,B=AIN[6]*r0+AIN[7]*g0+AIN[8]*b0;
    R=rrt(R);G=rrt(G);B=rrt(B); tmp[i]=sb(AOUT[0]*R+AOUT[1]*G+AOUT[2]*B); tmp[i+1]=sb(AOUT[3]*R+AOUT[4]*G+AOUT[5]*B); tmp[i+2]=sb(AOUT[6]*R+AOUT[7]*G+AOUT[8]*B);}
  const tConv = performance.now()-t0;
  return JSON.stringify({
    模拟器画布_参考: stat(refL),
    相机面板_实际: stat(panL),
    差值: { mean: +(stat(panL).mean - stat(refL).mean).toFixed(1), p50: stat(panL).p50 - stat(refL).p50, 暗部占比: +(stat(panL).dark_pct - stat(refL).dark_pct).toFixed(1) },
    toDisplay耗时_ms: +tConv.toFixed(2),
    渲染器: { outputColorSpace: r.outputColorSpace, toneMapping: r.toneMapping, exposure: r.toneMappingExposure },
    画布: [W, H] }, null, 1);
})()`, true));
console.log("异常:", logs.length ? logs.join(" | ") : "无");
ws.close(); chrome.kill(); process.exit(0);