import { img } from "./imgutil.mjs";
const a = img("D:/brilliant/assets/images/ScreenShot_2026-09-18_223149_426.png");
console.log(`截图 ${a.W}x${a.H}  通道 ${a.ch}`);
// 1) 找石板背景色 (11,16,32) 的分布范围 -> 定位 lidar 面板
let minX = 1e9, maxX = -1, minY = 1e9, maxY = -1, n = 0;
for (let y = 0; y < a.H; y++) for (let x = 0; x < a.W; x++) {
  const [r, g, b] = a.px(x, y);
  if (Math.abs(r - 11) <= 2 && Math.abs(g - 16) <= 2 && Math.abs(b - 32) <= 2) {
    n++; if (x < minX) minX = x; if (x > maxX) maxX = x; if (y < minY) minY = y; if (y > maxY) maxY = y;
  }
}
console.log(`石板背景色(11,16,32) 像素 ${n}，包围盒 x[${minX},${maxX}] y[${minY},${maxY}]  -> 尺寸 ${maxX-minX+1}x${maxY-minY+1}`);
// 2) 该区域内：红蓝渐变色占比、纯黑占比
let red = 0, blue = 0, mid = 0, black = 0, other = 0;
const X0 = Math.max(0, minX), X1 = Math.min(a.W - 1, maxX), Y0 = Math.max(0, minY), Y1 = Math.min(a.H - 1, maxY);
for (let y = Y0; y <= Y1; y++) for (let x = X0; x <= X1; x++) {
  const [r, g, b] = a.px(x, y);
  if (r < 20 && g < 20 && b < 40) continue;                  // 背景
  if (r < 18 && g < 18 && b < 18) { black++; continue; }      // 纯黑
  const br = b - r;
  if (br < -20) red++; else if (br > 20) blue++; else mid++;
}
const tot = red + blue + mid + black;
console.log(`面板内: 偏红 ${red} (${(100*red/tot).toFixed(1)}%)  偏蓝 ${blue} (${(100*blue/tot).toFixed(1)}%)  中性 ${mid} (${(100*mid/tot).toFixed(1)}%)  纯黑 ${black}`);
// 3) 逐行统计"非背景"像素数，找那条密带
const rows = [];
for (let y = Y0; y <= Y1; y++) {
  let c = 0;
  for (let x = X0; x <= X1; x++) { const [r, g, b] = a.px(x, y); if (!(Math.abs(r-11)<=2 && Math.abs(g-16)<=2 && Math.abs(b-32)<=2)) c++; }
  rows.push([y, c]);
}
const W = X1 - X0 + 1;
const peak = rows.reduce((m, r) => r[1] > m[1] ? r : m, [0, 0]);
const band = rows.filter(([, c]) => c > W * 0.85);
console.log(`面板宽 ${W}；最密行 y=${peak[0]} (${peak[1]} px)；打满(>85%)的行数 ${band.length}${band.length ? ` 位于 y=${band[0][0]}..${band[band.length-1][0]}` : ""}`);
console.log("抽样行:", rows.filter(([y]) => (y - Y0) % 12 === 0).map(([y, c]) => `${y-Y0}:${c}`).join("  "));