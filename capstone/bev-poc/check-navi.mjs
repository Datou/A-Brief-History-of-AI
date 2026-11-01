import { spawn } from "node:child_process";
import { writeFileSync } from "node:fs";
const CHROME = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const PORT = 9379;
const chrome = spawn(CHROME, ["--headless=new","--enable-unsafe-swiftshader","--hide-scrollbars",
  `--remote-debugging-port=${PORT}`,"--window-size=1440,900","--force-device-scale-factor=1",
  "--user-data-dir=D:\\brilliant\\_scratch\\chrome-profile11","--no-first-run","--no-default-browser-check","about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let t = null;
for (let i = 0; i < 60; i++) { try { const l = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json(); t = l.find((x) => x.type === "page"); if (t) break; } catch {} await sleep(500); }
if (!t) { console.log("chrome 未就绪"); chrome.kill(); process.exit(1); }
const ws = new WebSocket(t.webSocketDebuggerUrl);
let id = 0; const pend = new Map(); const logs = [];
ws.addEventListener("message", (e) => { const m = JSON.parse(e.data);
  if (m.id && pend.has(m.id)) { pend.get(m.id)(m); pend.delete(m.id); return; }
  if (m.method === "Runtime.exceptionThrown") logs.push("[异常] " + (m.params.exceptionDetails?.exception?.description || "").slice(0, 200)); });
await new Promise((r) => ws.addEventListener("open", r));
const send = (mm, p = {}) => { const i = ++id; ws.send(JSON.stringify({ id: i, method: mm, params: p })); return new Promise((r) => pend.set(i, r)); };
const ev = async (e, ap = false) => { const r = await send("Runtime.evaluate", { expression: e, returnByValue: true, awaitPromise: ap });
  if (r.result?.exceptionDetails) return "EXC: " + (r.result.exceptionDetails.exception?.description || "").slice(0, 300);
  return r.result?.result?.value; };
await send("Page.enable"); await send("Runtime.enable");
await send("Page.navigate", { url: "http://localhost:5173/?seed=42&world=city" });
for (let i = 0; i < 90; i++) { await sleep(1000); if ((await ev(`(()=>{const l=document.querySelector('#scene-loader');return l?String(l.hidden):'no'})()`)) === "true") { console.log(`场景加载完成 ${i+1}s`); break; } }
await sleep(3000);

const PROBE = `(async () => {
  const m = await import('/src/main.js'); const sim = m.sim, w = sim.world, p = sim.player;
  const nav = document.querySelectorAll('#sensor-panels canvas')[0], W = nav.width, H = nav.height;
  const dbg = nav.__dbg;
  if (!dbg) return JSON.stringify({ err: 'navi 画布没有 __dbg —— drawNavi 可能没跑' });
  const d = nav.getContext('2d').getImageData(0,0,W,H).data;
  const near=(r,g,b,tr,tg,tb,tol)=>Math.abs(r-tr)<=tol&&Math.abs(g-tg)<=tol&&Math.abs(b-tb)<=tol;
  const px=(x,y)=>{const k=(y*W+x)*4;return [d[k],d[k+1],d[k+2]];};
  // 用“绘制时”的变换投影
  const cs=Math.cos(dbg.heading), sn=Math.sin(dbg.heading);
  const proj=(x,z)=>{const dx=x-dbg.x,dz=z-dbg.z;return [dbg.ox+(dx*cs+dz*sn)*dbg.sc, dbg.oy-(dx*sn-dz*cs)*dbg.sc];};
  // 1) 蓝线覆盖范围（去掉终点旗/自车圆盘遮挡）
  let bMinX=1e9,bMaxX=-1,bMinY=1e9,bMaxY=-1,blue=0,gray=0,black=0,dark=0;
  for(let y=0;y<H;y++)for(let x=0;x<W;x++){const [r,g,b]=px(x,y);
    if(near(r,g,b,0x3e,0x6a,0xe1,24)){blue++;if(x<bMinX)bMinX=x;if(x>bMaxX)bMaxX=x;if(y<bMinY)bMinY=y;if(y>bMaxY)bMaxY=y;}
    if(near(r,g,b,0xb9,0xc0,0xcb,10))gray++;
    if(near(r,g,b,0x17,0x1a,0x20,18))black++;
    if(r<120&&g<120&&b<120)dark++;}
  // 2) 用绘制时变换重算整条路线的像素包围盒
  let pMinX=1e9,pMaxX=-1,pMinY=1e9,pMaxY=-1;
  for(const q of p.route.points){const [X,Y]=proj(q.x,q.z);if(X<pMinX)pMinX=X;if(X>pMaxX)pMaxX=X;if(Y<pMinY)pMinY=Y;if(Y>pMaxY)pMaxY=Y;}
  // 3) 终点旗像素 & 自车三角像素（用绘制时变换）
  const [dX,dY]=proj(p.route.points.at(-1).x,p.route.points.at(-1).z), [eX,eY]=proj(p.x,p.z);
  const flagPx=px(Math.round(dX),Math.round(dY)), egoPx=px(Math.round(eX),Math.round(eY-6));
  // 4) 车头朝上：找路线上前方 30m 的点，它必须在自车正上方（|dx|小、dy<0）
  let ahead=null,bestD=1e9;
  for(const q of p.route.points){const dS=q.s-p.s;if(dS<25||dS>35)continue;const [X,Y]=proj(q.x,q.z);const dd=Math.abs(X-eX);
    if(dd<bestD){bestD=dd;ahead=[+X.toFixed(1),+Y.toFixed(1)];}}
  // 5) 文字区（左下角）是否有深色像素
  let textPx=0; for(let y=H-32;y<H;y++)for(let x=0;x<170;x++){const [r,g,b]=px(x,y);if(r<130&&g<130&&b<130)textPx++;}
  return JSON.stringify({ dbg,
    px: { blue, consumedGray: gray, black, dark, blueBBox:[bMinX,bMinY,bMaxX,bMaxY],
          predBBox:[pMinX,pMaxX,pMinY,pMaxY].map(v=>+v.toFixed(1)),
          bboxErr:[+(bMinX-pMinX).toFixed(1),+(pMaxX-bMaxX).toFixed(1),+(bMinY-pMinY).toFixed(1),+(pMaxY-bMaxY).toFixed(1)],
          flagAt:[+dX.toFixed(1),+dY.toFixed(1)], flagPx, egoAt:[+eX.toFixed(1),+eY.toFixed(1)], egoPx,
          ahead30:[ahead,bestD&&+bestD.toFixed(2)], textPx },
    nav:{ remaining_m: sim.navigation().remaining_m, next_turn: sim.navigation().next_turn,
          turn_m: sim.navigation().turn_distance_m, instruction: sim.navigation().instruction ?? null,
          speed_kmh: Math.round(Math.abs(p.speed)*3.6) },
    stats: window.__sensorPanels.stats() });
})()`;

const a = await ev(PROBE, true);
console.log("【载入后】"); console.log(a);

// 转身 1.2 rad 再测一次：验证“车头朝上”是旋转出来的，不是碰巧 heading≈0
await ev(`(async()=>{const m=await import('/src/main.js');m.sim.player.heading+=1.2;m.scene.snap=true;return 'ok';})()`, true);
await sleep(1200);
const b = await ev(PROBE, true);
console.log("\n【heading +1.2 rad 后】"); console.log(b);

const navClip = await ev(`(()=>{const c=document.querySelectorAll('#sensor-panels canvas')[0];const r=c.getBoundingClientRect();return JSON.stringify({x:r.x,y:r.y,width:r.width,height:r.height})})()`);
const cr = JSON.parse(navClip);
const s2 = await send("Page.captureScreenshot", { format: "png", clip: { ...cr, scale: 3 } });
writeFileSync("out/navi-panel.png", Buffer.from(s2.result.data, "base64"));
console.log("\n导航面板特写(3x): out/navi-panel.png", (Buffer.from(s2.result.data,"base64").length/1024).toFixed(0), "KB");
const shot = await send("Page.captureScreenshot", { format: "png" });
writeFileSync("out/verify-navi.png", Buffer.from(shot.result.data, "base64"));
console.log("全页: out/verify-navi.png", (Buffer.from(shot.result.data,"base64").length/1024).toFixed(0), "KB");
console.log("异常:", logs.length ? logs.slice(0,6).join(" | ") : "无");
ws.close(); chrome.kill(); process.exit(0);