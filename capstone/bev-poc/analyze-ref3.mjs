import { decodePNG } from "./pngstats.mjs";
const { w, h, channels, data } = decodePNG(process.argv[2]);
const px = (x, y) => { const i = (y * w + x) * channels; return [data[i], data[i+1], data[i+2]]; };
const lum = (c) => 0.299*c[0] + 0.587*c[1] + 0.114*c[2];
const Y0 = 300;                        // 只分析下半部面板
console.log(`分析区域 y=${Y0}..${h}  (${w} x ${h - Y0})`);

// 精确颜色直方图（不量化）
const exact = new Map();
for (let y = Y0; y < h; y++) for (let x = 0; x < w; x++) {
  const c = px(x, y); const k = c.join(",");
  exact.set(k, (exact.get(k) || 0) + 1);
}
const tot = (h - Y0) * w;
console.log(`\n该区域内不同颜色数: ${exact.size}`);
console.log("前 18 种颜色:");
[...exact.entries()].sort((a,b)=>b[1]-a[1]).slice(0,18).forEach(([k,n])=>{
  const [r,g,b] = k.split(",").map(Number);
  console.log(`  #${[r,g,b].map(v=>v.toString(16).padStart(2,"0")).join("")}  ${(100*n/tot).toFixed(2)}%  rgb(${k})`);
});

// 亮度分级细图
const CW = 100, CH = 40;
const LV = " .:-=+*#%@";
console.log(`\n=== 亮度图（${LV} 由亮到暗，每格 ${(w/CW).toFixed(1)}x${((h-Y0)/CH).toFixed(1)} px）===`);
for (let cy = 0; cy < CH; cy++) {
  let line = "  ";
  for (let cx = 0; cx < CW; cx++) {
    const x0 = Math.floor(cx*w/CW), x1 = Math.max(x0+1, Math.floor((cx+1)*w/CW));
    const y0 = Y0 + Math.floor(cy*(h-Y0)/CH), y1 = Math.max(y0+1, Y0 + Math.floor((cy+1)*(h-Y0)/CH));
    let s = 0, n = 0;
    for (let y=y0;y<y1;y++) for (let x=x0;x<x1;x++) { s += lum(px(x,y)); n++; }
    const L = s/n;
    line += LV[Math.min(9, Math.floor((255 - L) / 25.6))];
  }
  console.log(line);
}

// 边缘密度图：该块内是否存在强梯度（>25）
console.log("\n=== 边缘图（# 有强边缘，. 弱边缘，空 平坦）===");
for (let cy = 0; cy < CH; cy++) {
  let line = "  ";
  for (let cx = 0; cx < CW; cx++) {
    const x0 = Math.max(1, Math.floor(cx*w/CW)), x1 = Math.min(w-2, Math.floor((cx+1)*w/CW));
    const y0 = Math.max(Y0+1, Y0 + Math.floor(cy*(h-Y0)/CH)), y1 = Math.min(h-2, Y0 + Math.floor((cy+1)*(h-Y0)/CH));
    let strong = 0, weak = 0, n = 0;
    for (let y=y0;y<y1;y++) for (let x=x0;x<x1;x++) {
      const g = Math.abs(lum(px(x+1,y)) - lum(px(x-1,y))) + Math.abs(lum(px(x,y+1)) - lum(px(x,y-1)));
      if (g > 25) strong++; else if (g > 10) weak++;
      n++;
    }
    line += strong > n*0.06 ? "#" : weak > n*0.06 ? "." : " ";
  }
  console.log(line);
}

// 列剖面：找竖直结构（每列的平均亮度突变）
console.log("\n列剖面（每 4 列一块的平均亮度，找竖直边界）:");
let prof = "";
for (let x = 0; x < w; x += 4) {
  let s = 0, n = 0;
  for (let y = Y0; y < h; y++) { s += lum(px(x,y)); n++; }
  prof += LV[Math.min(9, Math.floor((255 - s/n) / 25.6))];
}
console.log("  " + prof);