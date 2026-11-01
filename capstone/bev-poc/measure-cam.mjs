import { img } from "./imgutil.mjs";
// cam 面板在屏幕上的位置（面板列 scale 0.896，第 3 联）
const BOX = [14, 390, 283, 541];
function camStats(path) {
  const a = img(path);
  let sum = 0, n = 0, d20 = 0, d60 = 0, d90 = 0, mx = 0; const hist = new Array(8).fill(0);
  for (let y = BOX[1]; y < BOX[3]; y++) for (let x = BOX[0]; x < BOX[2]; x++) {
    const [r, g, b] = a.px(x, y);
    const L = 0.2126*r + 0.7152*g + 0.0722*b;
    sum += L; n++; if (L < 20) d20++; if (L < 60) d60++; if (L < 90) d90++; if (L > mx) mx = L;
    hist[Math.min(7, Math.floor(L / 32))]++;
  }
  return { 平均亮度: +(sum/n).toFixed(1), 最亮: +mx.toFixed(0),
    "L<20%": +(100*d20/n).toFixed(1), "L<60%": +(100*d60/n).toFixed(1), "L<90%": +(100*d90/n).toFixed(1),
    直方图_8档各占比: hist.map(v => +(100*v/n).toFixed(1)) };
}
console.log("修前 (out/final-page.png):");
console.log(JSON.stringify(camStats("out/final-page.png"), null, 1));
console.log("\n修后 (out/after-color-fix.png):");
console.log(JSON.stringify(camStats("out/after-color-fix.png"), null, 1));