// analyze-ref.mjs — 把参考图解码成结构化描述（我看不见图，只能这样"读"它）
import { decodePNG } from "./pngstats.mjs";

const img = decodePNG(process.argv[2]);
const { w, h, channels, data } = img;
console.log(`尺寸 ${w} x ${h}  通道 ${channels}  宽高比 ${(w / h).toFixed(3)}`);

const px = (x, y) => { const i = (y * w + x) * channels; return [data[i], data[i + 1], data[i + 2]]; };
const hex = ([r, g, b]) => "#" + [r, g, b].map((v) => v.toString(16).padStart(2, "0")).join("");

// 颜色统计（量化到 5 位）
const counts = new Map();
for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
  const [r, g, b] = px(x, y);
  const k = ((r >> 3) << 10) | ((g >> 3) << 5) | (b >> 3);
  const e = counts.get(k) || { n: 0, r: 0, g: 0, b: 0 };
  e.n++; e.r += r; e.g += g; e.b += b;
  counts.set(k, e);
}
const top = [...counts.values()].sort((a, b) => b.n - a.n).slice(0, 14);
console.log("\n主要颜色（前 14）:");
for (const e of top) {
  const c = [Math.round(e.r / e.n), Math.round(e.g / e.n), Math.round(e.b / e.n)];
  console.log(`  ${hex(c)}  ${(100 * e.n / (w * h)).toFixed(2)}%  rgb(${c.join(",")})`);
}

// 亮度分布
let dark = 0, mid = 0, light = 0;
for (let y = 0; y < h; y += 2) for (let x = 0; x < w; x += 2) {
  const [r, g, b] = px(x, y); const l = 0.299 * r + 0.587 * g + 0.114 * b;
  if (l < 85) dark++; else if (l < 170) mid++; else light++;
}
const tot = dark + mid + light;
console.log(`\n亮度分布: 暗 ${(100*dark/tot).toFixed(1)}%  中 ${(100*mid/tot).toFixed(1)}%  亮 ${(100*light/tot).toFixed(1)}%`);

// 边缘内容包围盒（相对"角落背景色"）
const bg = px(0, 0);
let minX = w, maxX = 0, minY = h, maxY = 0, content = 0;
for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
  const [r, g, b] = px(x, y);
  if (Math.abs(r - bg[0]) + Math.abs(g - bg[1]) + Math.abs(b - bg[2]) > 30) {
    content++;
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
  }
}
console.log(`角落背景色 ${hex(bg)}；非背景像素 ${(100*content/(w*h)).toFixed(1)}%；内容包围盒 x[${minX},${maxX}] y[${minY},${maxY}]`);

// 粗网格符号图：按色相/亮度归类
function sym(r, g, b) {
  const mx = Math.max(r, g, b), mn = Math.min(r, g, b);
  const l = (mx + mn) / 2;
  const sat = mx === mn ? 0 : (mx - mn) / (255 - Math.abs(2 * l - 255) || 1);
  if (sat < 0.12) return l > 200 ? " " : l > 130 ? "." : l > 60 ? ":" : "@";
  let hue;
  if (mx === r) hue = 60 * (((g - b) / (mx - mn)) % 6);
  else if (mx === g) hue = 60 * ((b - r) / (mx - mn) + 2);
  else hue = 60 * ((r - g) / (mx - mn) + 4);
  if (hue < 0) hue += 360;
  if (hue < 20 || hue >= 330) return "R";     // 红
  if (hue < 45) return "O";                    // 橙
  if (hue < 70) return "Y";                    // 黄
  if (hue < 160) return "G";                   // 绿
  if (hue < 200) return "C";                   // 青
  if (hue < 260) return "B";                   // 蓝
  return "M";                                  // 紫/品红
}
const CW = 68, CH = 48;
console.log("\n=== 结构图（每格 = 一块区域的主色；图例 R红 O橙 Y黄 G绿 C青 B蓝 M紫 @暗 :中灰 .亮灰 空=很亮）===");
for (let cy = 0; cy < CH; cy++) {
  let line = "  ";
  for (let cx = 0; cx < CW; cx++) {
    const x0 = Math.floor((cx * w) / CW), x1 = Math.max(x0 + 1, Math.floor(((cx + 1) * w) / CW));
    const y0 = Math.floor((cy * h) / CH), y1 = Math.max(y0 + 1, Math.floor(((cy + 1) * h) / CH));
    let r = 0, g = 0, b = 0, n = 0;
    for (let y = y0; y < y1; y += 2) for (let x = x0; x < x1; x += 2) { const c = px(x, y); r += c[0]; g += c[1]; b += c[2]; n++; }
    line += sym(r / n, g / n, b / n);
  }
  console.log(line);
}