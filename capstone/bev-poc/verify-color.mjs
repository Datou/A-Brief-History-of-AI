import { spawn } from "node:child_process";
import { writeFileSync } from "node:fs";
const CHROME = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const PORT = 9402;
const chrome = spawn(CHROME, ["--headless=new","--enable-unsafe-swiftshader","--hide-scrollbars",
  `--remote-debugging-port=${PORT}`,"--window-size=1440,900","--force-device-scale-factor=1",
  "--user-data-dir=D:\\brilliant\\_scratch\\chrome-profile23","--no-first-run","--no-default-browser-check","about:blank"], { stdio: "ignore" });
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

console.log("\n=== 面板画布 vs 模拟器画布（同一个相机，两条渲染路径）===");
console.log(await ev(`(async () => {
  const m = await import('/src/main.js');
  const sc = m.scene, sim = m.sim, r = sc.renderer, THREE = await import('three');
  const p = sim.player, ud = (sc.player && sc.player.userData) || {};
  // 与 sensor-panels.js 里 driverCam 完全相同的构造
  const cam = new THREE.PerspectiveCamera(sc.camera.fov || 52, 320/180, 0.1, 320);
  const eyeH = ud.eyeHeight || 1.27, fwd = ud.eyeForward ?? 0.15;
  const sn = Math.sin(p.heading), cs = Math.cos(p.heading);
  cam.position.set(p.x + sn*fwd - cs*0.3, eyeH, p.z - cs*fwd - sn*0.3);
  cam.lookAt(p.x + sn*25, eyeH, p.z - cs*25);
  cam.updateMatrixWorld(true); cam.updateProjectionMatrix();
  const gl = r.getContext();
  const prevRT = r.getRenderTarget();
  // A) 面板路径：渲染进 RT，回读线性值
  const rt = new THREE.WebGLRenderTarget(320, 180);
  r.setRenderTarget(rt); r.render(sc.scene, cam);
  const lin = new Uint8Array(320*180*4);
  await r.readRenderTargetPixelsAsync(rt, 0, 0, 320, 180, lin);
  r.setRenderTarget(prevRT);
  // 面板的补偿（与 sensor-panels.js toDisplay 同一套数学）
  const AIN=[0.59719,0.35458,0.04823,0.07600,0.90834,0.01566,0.02840,0.13383,0.83777];
  const AOUT=[1.60475,-0.53108,-0.07367,-0.10208,1.10813,-0.00605,-0.00327,-0.07276,1.07602];
  const rrt=v=>{const a=v*(v+0.0245786)-0.000090537,b=v*(0.983729*v+0.432951)+0.238081;return a/b;};
  const c01=v=>v<0?0:v>1?1:v;
  const sb=v=>{const c=c01(v);return Math.round(255*(c<=0.0031308?c*12.92:Math.pow(c,0.41666)*1.055-0.055));};
  const e=(r.toneMappingExposure??0.95)/0.6;
  const conv=new Uint8Array(lin.length);
  for(let i=0;i<lin.length;i+=4){
    const r0=(lin[i]/255)*e,g0=(lin[i+1]/255)*e,b0=(lin[i+2]/255)*e;
    let R=AIN[0]*r0+AIN[1]*g0+AIN[2]*b0, G=AIN[3]*r0+AIN[4]*g0+AIN[5]*b0, B=AIN[6]*r0+AIN[7]*g0+AIN[8]*b0;
    R=rrt(R);G=rrt(G);B=rrt(B);
    conv[i]=sb(AOUT[0]*R+AOUT[1]*G+AOUT[2]*B); conv[i+1]=sb(AOUT[3]*R+AOUT[4]*G+AOUT[5]*B); conv[i+2]=sb(AOUT[6]*R+AOUT[7]*G+AOUT[8]*B); conv[i+3]=255;
  }
  // B) 模拟器自己的路径：同一个相机画到画布（有 ACES + sRGB）
  const W = r.domElement.width, H = r.domElement.height;
  r.setRenderTarget(null); r.render(sc.scene, cam);
  const ref = new Uint8Array(W*H*4);
  gl.readPixels(0, 0, W, H, gl.RGBA, gl.UNSIGNED_BYTE, ref);
  // 画布路径的读回也是自下而上；两图都自下而上 -> 方向一致，直接降采样比较
  const ds = new Uint8Array(320*180*4);
  const bx = Math.floor(W/320), by = Math.floor(H/180);
  for (let y=0;y<180;y++) for (let x=0;x<320;x++){
    let sr=0,sg=0,sb2=0,n=0;
    for(let yy=y*by; yy<(y+1)*by; yy++) for(let xx=x*bx; xx<(x+1)*bx; xx++){const k=(yy*W+xx)*4; sr+=ref[k];sg+=ref[k+1];sb2+=ref[k+2];n++;}
    const k=(y*320+x)*4; ds[k]=Math.round(sr/n); ds[k+1]=Math.round(sg/n); ds[k+2]=Math.round(sb2/n); ds[k+3]=255;
  }
  const lum = (arr) => { const a=[]; for(let i=0;i<arr.length;i+=4) a.push(0.2126*arr[i]+0.7152*arr[i+1]+0.0722*arr[i+2]); a.sort((p,q)=>p-q);
    const q=(f)=>a[Math.floor(f*(a.length-1))]; return { mean:+(a.reduce((s,v)=>s+v,0)/a.length).toFixed(1), p10:+q(0.1).toFixed(0), p50:+q(0.5).toFixed(0), p90:+q(0.9).toFixed(0), max:+a[a.length-1].toFixed(0) }; };
  let sum=0, mx=0; for(let i=0;i<conv.length;i+=4){const d=Math.abs(conv[i]-ds[i])+Math.abs(conv[i+1]-ds[i+1])+Math.abs(conv[i+2]-ds[i+2]); sum+=d/3; if(d/3>mx)mx=d/3;}
  r.setRenderTarget(prevRT);
  return JSON.stringify({
    面板未补偿_线性原始: lum(lin),
    面板补偿后: lum(conv),
    模拟器画布_参考: lum(ds),
    补偿后vs参考_平均绝对差: +(sum/(320*180)).toFixed(2),
    补偿后vs参考_最大差: +mx.toFixed(0),
    未补偿vs参考_平均绝对差: (()=>{let s=0;for(let i=0;i<lin.length;i+=4)s+=(Math.abs(lin[i]-ds[i])+Math.abs(lin[i+1]-ds[i+1])+Math.abs(lin[i+2]-ds[i+2]))/3;return +(s/(320*180)).toFixed(2);})(),
    渲染器: { outputColorSpace: r.outputColorSpace, toneMapping: r.toneMapping, exposure: r.toneMappingExposure },
    画布尺寸: [W, H] }, null, 1);
})()`, true));
console.log("异常:", logs.length ? logs.join(" | ") : "无");
ws.close(); chrome.kill(); process.exit(0);