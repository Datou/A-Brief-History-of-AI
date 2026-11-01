import { spawn } from "node:child_process";
import { writeFileSync } from "node:fs";
const CHROME = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const PORT = 9388;
const chrome = spawn(CHROME, ["--headless=new","--enable-unsafe-swiftshader","--hide-scrollbars",
  `--remote-debugging-port=${PORT}`,"--window-size=1440,900","--force-device-scale-factor=1",
  "--user-data-dir=D:\\brilliant\\_scratch\\chrome-profile16","--no-first-run","--no-default-browser-check","about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let t = null;
for (let i = 0; i < 60; i++) { try { const l = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json(); t = l.find((x) => x.type === "page"); if (t) break; } catch {} await sleep(500); }
const ws = new WebSocket(t.webSocketDebuggerUrl);
let id = 0; const pend = new Map(); const logs = [];
ws.addEventListener("message", (e) => { const m = JSON.parse(e.data);
  if (m.id && pend.has(m.id)) { pend.get(m.id)(m); pend.delete(m.id); return; }
  if (m.method === "Runtime.exceptionThrown") logs.push("[异常] " + (m.params.exceptionDetails?.exception?.description || "").slice(0,180)); });
await new Promise((r) => ws.addEventListener("open", r));
const send = (mm, p = {}) => { const i = ++id; ws.send(JSON.stringify({ id: i, method: mm, params: p })); return new Promise((r) => pend.set(i, r)); };
const ev = async (e, ap = false) => { const r = await send("Runtime.evaluate", { expression: e, returnByValue: true, awaitPromise: ap });
  if (r.result?.exceptionDetails) return "EXC: " + (r.result.exceptionDetails.exception?.description || "").slice(0,250);
  return r.result?.result?.value; };
await send("Page.enable"); await send("Runtime.enable");
await send("Page.navigate", { url: "http://localhost:5173/?seed=42&world=city" });
for (let i = 0; i < 90; i++) { await sleep(1000); if ((await ev(`(()=>{const l=document.querySelector('#scene-loader');return l?String(l.hidden):'no'})()`)) === "true") { console.log(`场景加载完成 ${i+1}s`); break; } }
await sleep(2500);

console.log("=== navi 面板标签与内容核对（用合成后的真实颜色）===");
console.log(await ev(`(() => {
  const c = document.querySelectorAll('#sensor-panels canvas')[0], W=c.width, H=c.height;
  const d = c.getContext('2d').getImageData(0,0,W,H).data;
  const px=(x,y)=>{const k=(y*W+x)*4;return [d[k],d[k+1],d[k+2]];};
  const near=(r,g,b,t,to)=>Math.abs(r-t[0])<=to&&Math.abs(g-t[1])<=to&&Math.abs(b-t[2])<=to;
  // 药丸 = rgba(10,14,24,.66) 叠 #f3f4f6 -> ~ (89,92,100)
  let pMinX=1e9,pMaxX=-1,pMinY=1e9,pMaxY=-1,pill=0,glyph=0;
  for(let y=0;y<40;y++)for(let x=0;x<W;x++){const [r,g,b]=px(x,y);
    if(near(r,g,b,[89,92,100],14)){pill++;if(x<pMinX)pMinX=x;if(x>pMaxX)pMaxX=x;if(y<pMinY)pMinY=y;if(y>pMaxY)pMaxY=y;}
    if(near(r,g,b,[238,242,248],12)) glyph++; }
  // 期望宽度 = measureText('NAVI') + 16
  const ctx = c.getContext('2d'); ctx.save(); ctx.font='600 12px system-ui, sans-serif';
  const tw = ctx.measureText('NAVI').width; ctx.restore();
  // 底部文字（距离 + 机动提示）区域
  let t1=0,t2=0;
  for(let y=H-26;y<H-8;y++)for(let x=4;x<200;x++){const [r,g,b]=px(x,y); if(r<70&&g<70&&b<70) t1++;}
  for(let y=H-12;y<H-2;y++)for(let x=4;x<300;x++){const [r,g,b]=px(x,y); if(r>80&&r<160&&g>90&&g<160&&b>100&&b<170) t2++;}
  return JSON.stringify({ labelPill:{ x:[pMinX,pMaxX], y:[pMinY,pMaxY], w:pMaxX-pMinX+1, h:pMaxY-pMinY+1,
      pillPixels:pill, glyphPixels:glyph, expectedW:Math.round(tw+16), matches: Math.abs((pMaxX-pMinX+1)-(tw+16))<=3 },
    textRow1_darkPx:t1, textRow2_grayPx:t2, naviDbg:c.__dbg }, null, 1);
})()`));

console.log("\n=== 右侧 x>1100,y<300 区域是否已是实时世界画面（不再有玻璃卡片）===");
const clipR = JSON.stringify({x:1100,y:10,width:300,height:300});
console.log(await ev(`(() => {
  // 用平台自己 world-canvas 的像素没法直接读（同一 WebGL 上下文），改从合成层看：读顶部导航HUD的 DOM 状态即可
  const nh = document.querySelector('.navigation-hud');
  return JSON.stringify({ navHudDisplay: getComputedStyle(nh).display, navHudRect: (r=>[Math.round(r.width),Math.round(r.height)])(nh.getBoundingClientRect()),
    remainingTextStillUpdated: document.getElementById('remaining').textContent });
})()`));

const r1 = await ev(`(()=>{const c=document.querySelectorAll('#sensor-panels canvas')[0];const r=c.getBoundingClientRect();return JSON.stringify({x:r.x,y:r.y,width:r.width,height:r.height})})()`);
const cr = JSON.parse(r1);
const s2 = await send("Page.captureScreenshot", { format: "png", clip: { ...cr, scale: 3 } });
writeFileSync("out/navi-panel.png", Buffer.from(s2.result.data, "base64"));
console.log("\nnavi 特写: out/navi-panel.png", (Buffer.from(s2.result.data,"base64").length/1024).toFixed(0),"KB");
const r2 = await ev(`(()=>{const w=document.getElementById('sensor-panels');const r=w.getBoundingClientRect();return JSON.stringify({x:r.x-4,y:r.y-4,width:r.width+8,height:r.height+8})})()`);
const cr2 = JSON.parse(r2);
const s3 = await send("Page.captureScreenshot", { format: "png", clip: { ...cr2, scale: 2 } });
writeFileSync("out/panels-4up.png", Buffer.from(s3.result.data, "base64"));
console.log("四联面板: out/panels-4up.png", (Buffer.from(s3.result.data,"base64").length/1024).toFixed(0),"KB");
const shot = await send("Page.captureScreenshot", { format: "png" });
writeFileSync("out/verify-navi2.png", Buffer.from(shot.result.data, "base64"));
console.log("全页: out/verify-navi2.png", (Buffer.from(shot.result.data,"base64").length/1024).toFixed(0),"KB");
console.log("异常:", logs.length ? logs.join(" | ") : "无");
ws.close(); chrome.kill(); process.exit(0);