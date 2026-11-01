import { img } from "./imgutil.mjs";
const a = img("D:/brilliant/assets/images/ScreenShot_2026-09-18_223149_426.png");
// 用红蓝渐变端色定位 lidar 面板（深度模式的两端很饱和，不会和世界画面混淆）
let minX = 1e9, maxX = -1, minY = 1e9, maxY = -1, n = 0;
for (let y = 0; y < a.H; y++) for (let x = 0; x < a.W; x++) {
  const [r, g, b] = a.px(x, y);
  const isRedEnd = r > 150 && b < 110 && r - b > 60;
  const isBlueEnd = b > 140 && r < 100 && b - r > 60;
  if (isRedEnd || isBlueEnd) { n++; if (x<minX)minX=x; if(x>maxX)maxX=x; if(y<minY)minY=y; if(y>maxY)maxY=y; }
}
console.log(`渐变端色像素 ${n}，包围盒 x[${minX},${maxX}] y[${minY},${maxY}] -> ${maxX-minX+1}x${maxY-minY+1}`);
const X0 = minX, X1 = maxX, Y0 = minY, Y1 = maxY, W = X1-X0+1, H = Y1-Y0+1;
// 背景判定：非常暗且偏蓝（石板色 #0b1020 的近似）
const isBg = (r, g, b) => r < 26 && g < 30 && b < 46 && b >= r;
let bg = 0, paint = 0;
for (let y = Y0; y <= Y1; y++) for (let x = X0; x <= X1; x++) {
  const [r, g, b] = a.px(x, y);
  if (isBg(r, g, b)) bg++; else paint++;
}
const pctP = (100*paint/(W*H)).toFixed(1), pctB = (100*bg/(W*H)).toFixed(1);
console.log("面板区域内: 绘制 " + paint + " (" + pctP + "%)  背景(无信号) " + bg + " (" + pctB + "%)");
// 逐行找"中间的连续背景块"——若有，那就是可见的无信号区（遮挡阴影）
const blobs = [];
for (let y = Y0; y <= Y1; y++) {
  let run = 0, runStart = -1, best = 0, bestStart = -1;
  for (let x = X0; x <= X1; x++) {
    const [r, g, b] = a.px(x, y);
    if (isBg(r, g, b)) { if (run === 0) runStart = x; run++; if (run > best) { best = run; bestStart = runStart; } }
    else run = 0;
  }
  if (best > W * 0.06) blobs.push({ y: y - Y0, len: best, from: bestStart - X0, to: bestStart - X0 + best - 1 });
}
console.log(`\n行内连续背景块(>6% 宽) 共 ${blobs.length} 处：`);
for (const b of blobs.slice(0, 14)) console.log(`  行 ${String(b.y).padStart(4)}: x ${b.from}..${b.to}  宽 ${b.len} (${(100*b.len/W).toFixed(0)}%)`);
if (blobs.length > 14) console.log(`  ... 其余 ${blobs.length - 14} 处`);
// 逐行统计绘制宽度，看整体形态
console.log("\n逐行绘制宽度（每 8 行抽样）：");
const prof = [];
for (let y = Y0; y <= Y1; y++) {
  let c = 0;
  for (let x = X0; x <= X1; x++) { const [r, g, b] = a.px(x, y); if (!isBg(r, g, b)) c++; }
  prof.push(c);
}
console.log("  " + prof.filter((_, i) => i % 8 === 0).join(" "));