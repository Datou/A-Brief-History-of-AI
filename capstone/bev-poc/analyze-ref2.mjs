import { decodePNG } from "./pngstats.mjs";
const { w, h, channels, data } = decodePNG(process.argv[2]);
const px = (x, y) => { const i = (y * w + x) * channels; return [data[i], data[i + 1], data[i + 2]]; };
const hex = (c) => "#" + c.map((v) => Math.round(v).toString(16).padStart(2, "0")).join("");

// 行剖面：找水平分带
console.log("行剖面（每 8 行一块）：行号  均值色  行内标准差  最亮/最暗");
const bands = [];
for (let y0 = 0; y0 < h; y0 += 8) {
  let r = 0, g = 0, b = 0, n = 0, vals = [];
  for (let y = y0; y < Math.min(h, y0 + 8); y++) for (let x = 0; x < w; x += 2) { const c = px(x, y); r += c[0]; g += c[1]; b += c[2]; vals.push(0.299*c[0]+0.587*c[1]+0.114*c[2]); n++; }
  const m = [r/n, g/n, b/n];
  const mean = vals.reduce((a,v)=>a+v,0)/vals.length;
  const sd = Math.sqrt(vals.reduce((a,v)=>a+(v-mean)**2,0)/vals.length);
  bands.push({ y0, m, sd });
  if (y0 % 24 === 0) console.log(`  y=${String(y0).padStart(3)}  ${hex(m)}  sd=${sd.toFixed(1).padStart(5)}`);
}
// 找突变
console.log("\n水平分带边界（相邻块均值色差 > 40）:");
for (let i = 1; i < bands.length; i++) {
  const d = Math.abs(bands[i].m[0]-bands[i-1].m[0]) + Math.abs(bands[i].m[1]-bands[i-1].m[1]) + Math.abs(bands[i].m[2]-bands[i-1].m[2]);
  if (d > 40) console.log(`  y≈${bands[i].y0}  ${hex(bands[i-1].m)} -> ${hex(bands[i].m)}  (Δ${d.toFixed(0)})`);
}

// 顶部区域细看（假设是透视/照片区）
console.log("\n顶部 0-40% 细化（每格 1/34 宽 x 1/26 高，符号同上）:");
function sym(r, g, b) {
  const mx = Math.max(r,g,b), mn = Math.min(r,g,b), l = (mx+mn)/2;
  const sat = mx === mn ? 0 : (mx-mn)/(255-Math.abs(2*l-255)||1);
  if (sat < 0.12) return l > 200 ? " " : l > 130 ? "." : l > 60 ? ":" : "@";
  let hue; if (mx===r) hue = 60*(((g-b)/(mx-mn))%6); else if (mx===g) hue = 60*((b-r)/(mx-mn)+2); else hue = 60*((r-g)/(mx-mn)+4);
  if (hue < 0) hue += 360;
  return hue<20||hue>=330?"R":hue<45?"O":hue<70?"Y":hue<160?"G":hue<200?"C":hue<260?"B":"M";
}
const CW = 86, CH = 30, Y1 = Math.floor(h * 0.42);
for (let cy = 0; cy < CH; cy++) {
  let line = "  ";
  for (let cx = 0; cx < CW; cx++) {
    const x0 = Math.floor(cx*w/CW), x1 = Math.max(x0+1, Math.floor((cx+1)*w/CW));
    const y0 = Math.floor(cy*Y1/CH), y1 = Math.max(y0+1, Math.floor((cy+1)*Y1/CH));
    let r=0,g=0,b=0,n=0;
    for (let y=y0;y<y1;y++) for (let x=x0;x<x1;x++) { const c=px(x,y); r+=c[0];g+=c[1];b+=c[2];n++; }
    line += sym(r/n,g/n,b/n);
  }
  console.log(line);
}
console.log("\n底部 60% 细化:");
const Y2 = Math.floor(h*0.42);
for (let cy = 0; cy < 26; cy++) {
  let line = "  ";
  for (let cx = 0; cx < CW; cx++) {
    const x0 = Math.floor(cx*w/CW), x1 = Math.max(x0+1, Math.floor((cx+1)*w/CW));
    const y0 = Y2 + Math.floor(cy*(h-Y2)/26), y1 = Math.max(y0+1, Y2 + Math.floor((cy+1)*(h-Y2)/26));
    let r=0,g=0,b=0,n=0;
    for (let y=y0;y<y1;y++) for (let x=x0;x<x1;x++) { const c=px(x,y); r+=c[0];g+=c[1];b+=c[2];n++; }
    line += sym(r/n,g/n,b/n);
  }
  console.log(line);
}