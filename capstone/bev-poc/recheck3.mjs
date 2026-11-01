import { img, region, ink } from "./imgutil.mjs";
const a = img("out/panels-4up.png");
console.log("四联面板 2x:", a.W + "x" + a.H, "ch=" + a.ch);
const seg = a.H / 4;
for (let s = 0; s < 4; s++) {
  const Y0 = Math.round(s*seg)+6, Y1 = Math.round((s+1)*seg)-6;
  const colors = new Set(); let dark = 0, n = 0;
  for (let y = Y0; y < Y1; y++) for (let x = 6; x < a.W-6; x++) { const [r,g,b] = a.px(x,y);
    colors.add((r>>4)+','+(g>>4)+','+(b>>4)); n++; if ((r+g+b)/3 < 90) dark++; }
  console.log(`  第${s+1}联 y${Y0}-${Y1}: 不同色(4bit) ${String(colors.size).padStart(4)}  暗像素 ${(100*dark/n).toFixed(1)}%`);
}
const b = img("out/navi-final.png");
console.log("\nnavi 特写 3x:", b.W + "x" + b.H, "ch=" + b.ch);
console.log("  墨迹像素(文字/旗/自车):", region(b, 0, 0, b.W, b.H, ink));
const colors = new Set(); for (let y=0;y<b.H;y++) for (let x=0;x<b.W;x++){const [r,g,bl]=b.px(x,y); colors.add((r>>4)+','+(g>>4)+','+(bl>>4));}
console.log("  不同色(4bit):", colors.size);
// 路线蓝 / 底色 / 路网灰 在 3x 特写里的占比
const routeB = (r,g,bl)=>Math.abs(r-62)<=32&&Math.abs(g-106)<=32&&Math.abs(bl-225)<=32;
const fill   = (r,g,bl)=>Math.abs(r-243)<=4&&Math.abs(g-244)<=4&&Math.abs(bl-246)<=4;
const road   = (r,g,bl)=>Math.abs(r-215)<=10&&Math.abs(g-219)<=10&&Math.abs(bl-225)<=10;
const tot = b.W*b.H;
for (const [n,f] of [["路线蓝",routeB],["地图底色",fill],["路网灰",road]])
  console.log(`  ${n}: ${region(b,0,0,b.W,b.H,f)} px (${(100*region(b,0,0,b.W,b.H,f)/tot).toFixed(1)}%)`);