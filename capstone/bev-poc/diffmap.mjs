import { decodePNG } from "./pngstats.mjs";
const A = decodePNG("out/frozen-hud-on.png"), B = decodePNG("out/frozen-hud-off.png");
const da = A.data, db = B.data, W = 1414, H = 800;
const ch = (x,y) => { const k=(y*W+x)*4; return Math.abs(da[k]-db[k])+Math.abs(da[k+1]-db[k+1])+Math.abs(da[k+2]-db[k+2]); };
// 粗粒度差异热图：56 列 x 20 行，字符密度
console.log("差异分布热图（每格 = 25x40 px，字符 = 该格变化像素占比）");
let legend = " .:-=+*#%@";
for (let gy = 0; gy < 20; gy++) {
  let line = String(gy*40).padStart(4) + " ";
  for (let gx = 0; gx < 56; gx++) {
    let n = 0, tot = 0;
    for (let y = gy*40; y < gy*40+40; y++) for (let x = gx*25; x < gx*25+25; x++) { tot++; if (ch(x,y) > 8) n++; }
    line += legend[Math.min(9, Math.floor(9 * n / tot))];
  }
  console.log(line);
}
console.log("     " + Array.from({length:56},(_,i)=> i%4===0 ? String(i*25).slice(-1) : " ").join(""));
console.log("\n=== 分区域统计 ===");
function box(name, X0,Y0,X1,Y1) {
  let n=0, sum=0, tot=0, samp=[];
  for (let y=Y0;y<Y1;y++) for (let x=X0;x<X1;x++) { tot++; const c=ch(x,y); if (c>8){n++; if(samp.length<3){const k=(y*W+x)*4; samp.push(`(${x},${y}) ${da[k]},${da[k+1]},${da[k+2]} -> ${db[k]},${db[k+1]},${db[k+2]}`);} } sum+=c; }
  console.log(`  ${name.padEnd(22)} 变化 ${String(n).padStart(6)}/${tot} (${(100*n/tot).toFixed(1)}%)  平均差 ${(sum/tot).toFixed(2)}`);
  for (const s of samp) console.log("       e.g. " + s);
}
box("topbar (27,22,355,70)", 27,22,355,70);
box("导航卡片 (1163,22,1387,87)", 1163,22,1387,87);
box("小地图 (1207,97,1387,279)", 1207,97,1387,279);
box("顶部中段 (400,7,1150,230)", 400,7,1150,230);
box("底部 HUD (344,707,1070,783)", 344,707,1070,783);
box("左下我的面板位 (14,78,283,696)", 14,78,283,696);
box("右中空区 (1390,300,1414,700)", 1390,300,1414,700);