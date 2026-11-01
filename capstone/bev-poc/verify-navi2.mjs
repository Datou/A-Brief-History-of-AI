import { spawn } from "node:child_process";
import { writeFileSync } from "node:fs";
const CHROME = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const PORT = 9386;
const chrome = spawn(CHROME, ["--headless=new","--enable-unsafe-swiftshader","--hide-scrollbars",
  `--remote-debugging-port=${PORT}`,"--window-size=1440,900","--force-device-scale-factor=1",
  "--user-data-dir=D:\\brilliant\\_scratch\\chrome-profile15","--no-first-run","--no-default-browser-check","about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let t = null;
for (let i = 0; i < 60; i++) { try { const l = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json(); t = l.find((x) => x.type === "page"); if (t) break; } catch {} await sleep(500); }
const ws = new WebSocket(t.webSocketDebuggerUrl);
let id = 0; const pend = new Map(); const logs = [];
ws.addEventListener("message", (e) => { const m = JSON.parse(e.data);
  if (m.id && pend.has(m.id)) { pend.get(m.id)(m); pend.delete(m.id); return; }
  if (m.method === "Runtime.exceptionThrown") logs.push("[异常] " + (m.params.exceptionDetails?.exception?.description || "").slice(0,180));
  if (m.method === "Runtime.consoleAPICalled" && m.params.type === "error") logs.push("[console.error] " + m.params.args.map(a=>a.value??a.description??"").join(" ").slice(0,180)); });
await new Promise((r) => ws.addEventListener("open", r));
const send = (mm, p = {}) => { const i = ++id; ws.send(JSON.stringify({ id: i, method: mm, params: p })); return new Promise((r) => pend.set(i, r)); };
const ev = async (e, ap = false) => { const r = await send("Runtime.evaluate", { expression: e, returnByValue: true, awaitPromise: ap });
  if (r.result?.exceptionDetails) return "EXC: " + (r.result.exceptionDetails.exception?.description || "").slice(0,250);
  return r.result?.result?.value; };
await send("Page.enable"); await send("Runtime.enable");
await send("Page.navigate", { url: "http://localhost:5173/?seed=42&world=city" });
let ok = false;
for (let i = 0; i < 90; i++) { await sleep(1000); if ((await ev(`(()=>{const l=document.querySelector('#scene-loader');return l?String(l.hidden):'no'})()`)) === "true") { ok = true; console.log(`场景加载完成 ${i+1}s`); break; } }
if (!ok) { console.log("!! 未加载（疑似语法错误）", logs.slice(0,4).join(" | ")); ws.close(); chrome.kill(); process.exit(1); }
await sleep(3000);

console.log("\n=== 1. 右侧导航 HUD 是否隐藏 / 我的面板列是否避开 topbar ===");
console.log(await ev(`(() => {
  const nh = document.querySelector('.navigation-hud'), mm = document.querySelector('#minimap');
  const sp = document.getElementById('sensor-panels'), bar = document.querySelector('.topbar');
  const spR = sp.getBoundingClientRect(), barR = bar.getBoundingClientRect();
  const overlapped = !(spR.top >= barR.bottom || spR.bottom <= barR.top || spR.left >= barR.right || spR.right <= barR.left);
  // 右侧区域是否还有非世界画面（白色玻璃卡片像素）
  return JSON.stringify({
    navHudDisplay: nh ? getComputedStyle(nh).display : '不存在',
    minimapDisplay: mm ? getComputedStyle(mm).display : '不存在',
    minimapRect: mm ? [Math.round(mm.getBoundingClientRect().width), Math.round(mm.getBoundingClientRect().height)] : null,
    topbar: [Math.round(barR.x),Math.round(barR.y),Math.round(barR.width),Math.round(barR.height)],
    stack: [Math.round(spR.x),Math.round(spR.y),Math.round(spR.width),Math.round(spR.height)],
    scale: sp.dataset.scale, overlapConTopbar: overlapped,
    stackBottom: Math.round(spR.bottom), viewportH: innerHeight }, null, 1);
})()`));

console.log("\n=== 2. navi 面板仍然正常（标签可见 + 数据不变）===");
console.log(await ev(`(() => {
  const c = document.querySelectorAll('#sensor-panels canvas')[0], W=c.width, H=c.height;
  const r = c.getBoundingClientRect();
  const d = c.getContext('2d').getImageData(0,0,W,H).data;
  const px=(x,y)=>{const k=(y*W+x)*4;return [d[k],d[k+1],d[k+2]];};
  // 标签药丸区域（左上角 6..70 x 6..26）是否画了深色底+浅色字
  let pillDark=0, pillText=0;
  for(let y=6;y<26;y++)for(let x=6;x<70;x++){const [r2,g2,b2]=px(x,y); if(r2<80&&g2<80&&b2<90) pillDark++; if(r2>200&&g2>200&&b2>210) pillText++;}
  return JSON.stringify({ canvasBuf:[W,H], screenRect:[Math.round(r.x),Math.round(r.y),Math.round(r.width),Math.round(r.height)],
    labelPill:{ darkBgPixels: pillDark, lightGlyphPixels: pillText, visible: pillDark>120 && pillText>30 },
    naviDbg: c.__dbg, panels: document.querySelectorAll('#sensor-panels canvas').length });
})()`));

console.log("\n=== 3. 四个面板各自还有内容（非空）===");
console.log(await ev(`(() => {
  const out = [];
  document.querySelectorAll('#sensor-panels canvas').forEach((c,i)=>{
    const d = c.getContext('2d').getImageData(0,0,c.width,c.height).data;
    const s = new Set(); for (let k=0;k<d.length;k+=4) s.add((d[k]>>3)+','+(d[k+1]>>3)+','+(d[k+2]>>3));
    out.push({ i, distinctColors: s.size });
  });
  return JSON.stringify(out);
})()`));

console.log("\n=== 4. 帧率 / 耗时 / 异常 ===");
console.log(await ev(`JSON.stringify(window.__sensorPanels.stats())`));
await sleep(2000);
console.log("2s 后:", await ev(`JSON.stringify(window.__sensorPanels.stats())`));

const shot = await send("Page.captureScreenshot", { format: "png" });
writeFileSync("out/verify-navi2.png", Buffer.from(shot.result.data, "base64"));
console.log("\n全页截图: out/verify-navi2.png", (Buffer.from(shot.result.data,"base64").length/1024).toFixed(0), "KB");
console.log("异常:", logs.length ? logs.slice(0,6).join(" | ") : "无");
ws.close(); chrome.kill(); process.exit(0);