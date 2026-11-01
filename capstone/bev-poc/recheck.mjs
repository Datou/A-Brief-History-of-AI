import { decodePNG } from "./pngstats.mjs";
// 正确的像素访问：步长 = channels（colorType 2 -> 3 字节/像素，不是 4）
function img(path) {
  const i = decodePNG(path);
  const ch = i.channels, W = i.w, d = i.data;
  if (d.length !== W * i.h * ch) throw new Error("解码不完整: " + path);
  return { W, H: i.h, ch, d,
    px: (x, y) => { const k = (y * W + x) * ch; return [d[k], d[k+1], d[k+2]]; } };
}
function region(a, X0, Y0, X1, Y1, f) { let n = 0; for (let y=Y0;y<Y1;y++) for (let x=X0;x<X1;x++) if (f(...a.px(x,y))) n++; return n; }
function diff(A, B, X0=0, Y0=0, X1=null, Y1=null, tol=8) {
  X1 ??= A.W; Y1 ??= A.H; let n=0, minX=1e9,maxX=-1,minY=1e9,maxY=-1;
  for (let y=Y0;y<Y1;y++) for (let x=X0;x<X1;x++) { const p=A.px(x,y), q=B.px(x,y);
    if (Math.abs(p[0]-q[0])+Math.abs(p[1]-q[1])+Math.abs(p[2]-q[2])>tol) { n++; if(x<minX)minX=x; if(x>maxX)maxX=x; if(y<minY)minY=y; if(y>maxY)maxY=y; } }
  return { n, bbox: n ? [minX,minY,maxX,maxY] : null };
}
console.log("=== 0. 解码自检（步长修正后）===");
for (const f of ["out/frozen-hud-on.png","out/frozen-hud-off.png","out/frozen-hud-off-2.png","out/iso-on.png","out/iso-off.png"]) {
  const a = img(f); console.log("  " + f.padEnd(30) + a.W + "x" + a.H + " ch=" + a.ch + " 字节数=" + a.d.length + " 完整=是");
}

console.log("\n=== 1. 噪声底与 A/B 差集（步长修正后重算）===");
const on = img("out/frozen-hud-on.png"), off = img("out/frozen-hud-off.png"), off2 = img("out/frozen-hud-off-2.png");
console.log("  噪声底 off vs off-2        :", JSON.stringify(diff(off, off2)));
const dAB = diff(on, off);
console.log("  切 HUD 显隐 on vs off      :", JSON.stringify(dAB));
console.log("  导航 HUD DOM 矩形          : [1163,22] .. [1386,278]");
if (dAB.bbox) console.log("  差集 bbox                  :", JSON.stringify(dAB.bbox));
const dAll = diff(on, off, 1163, 22, 1387, 279);
const dOut = (() => { const A=on,B=off; let n=0; for(let y=0;y<A.H;y++)for(let x=0;x<A.W;x++){const inH=x>=1163&&x<1387&&y>=22&&y<279; if(inH)continue; const p=A.px(x,y),q=B.px(x,y); if(Math.abs(p[0]-q[0])+Math.abs(p[1]-q[1])+Math.abs(p[2]-q[2])>8)n++;} return n; })();
console.log("  HUD 矩形内变化像素         :", dAll.n, " / ", (1387-1163)*(279-22));
console.log("  HUD 矩形外变化像素         :", dOut);

console.log("\n=== 2. 区域颜色分类（步长修正后重算）===");
const ink     = (r,g,b) => (r+g+b)/3 < 200;
const mapFill = (r,g,b) => Math.abs(r-243)<=4 && Math.abs(g-244)<=4 && Math.abs(b-246)<=4;
const roadGy  = (r,g,b) => Math.abs(r-208)<=9 && Math.abs(g-211)<=9 && Math.abs(b-216)<=9;
const routeB  = (r,g,b) => Math.abs(r-62)<=32 && Math.abs(g-106)<=32 && Math.abs(b-225)<=32;
const bright  = (r,g,b) => (r+g+b)/3 > 240;
const rows = [
  ["导航卡片 1163,22,1387,87", [1163,22,1387,87], { ink, bright }],
  ["小地图  1207,97,1387,279", [1207,97,1387,279], { ink, mapFill, roadGray: roadGy, routeBlue: routeB }],
  ["对照 背景带 1100,22,1160,279", [1100,22,1160,279], { ink, mapFill }],
  ["对照 topbar 27,22,355,70", [27,22,355,70], { ink, bright }],
  ["对照 左下(我的面板已隐) 14,78,283,696", [14,78,283,696], { ink }],
];
for (const [name, box, fs] of rows) {
  for (const [mn, f] of Object.entries(fs)) {
    const a = region(on, ...box, f), b = region(off, ...box, f);
    console.log("  " + name.padEnd(38) + mn.padEnd(10) + String(a).padStart(7) + String(b).padStart(8) + String(b-a).padStart(8));
  }
}