import { decodePNG } from "./pngstats.mjs";
function stats(path) {
  const A = decodePNG(path), d = A.data, W = 1414;
  const px = (x,y) => { const k=(y*W+x)*4; return [d[k],d[k+1],d[k+2]]; };
  const count = (X0,Y0,X1,Y1,f) => { let n=0; for(let y=Y0;y<Y1;y++)for(let x=X0;x<X1;x++) if(f(...px(x,y))) n++; return n; };
  const ink     = (r,g,b) => (r+g+b)/3 < 200;                     // 文字/图标/旗标
  const mapFill = (r,g,b) => Math.abs(r-243)<=4 && Math.abs(g-244)<=4 && Math.abs(b-246)<=4;  // 小地图底色
  const roadGy  = (r,g,b) => Math.abs(r-208)<=9 && Math.abs(g-211)<=9 && Math.abs(b-216)<=9;
  const routeB  = (r,g,b) => Math.abs(r-62)<=32 && Math.abs(g-106)<=32 && Math.abs(b-225)<=32;
  const bright  = (r,g,b) => (r+g+b)/3 > 240;                     // 白玻璃卡片
  return {
    "导航卡片 1163,22,1387,87": { ink: count(1163,22,1387,87,ink), bright: count(1163,22,1387,87,bright) },
    "小地图  1207,97,1387,279": { ink: count(1207,97,1387,279,ink), mapFill: count(1207,97,1387,279,mapFill), roadGray: count(1207,97,1387,279,roadGy), routeBlue: count(1207,97,1387,279,routeB) },
    "对照 topbar 27,22,355,70": { ink: count(27,22,355,70,ink), bright: count(27,22,355,70,bright) },
    "对照 页面背景 1100,22,1160,279": { ink: count(1100,22,1160,279,ink), mapFill: count(1100,22,1160,279,mapFill) },
    "对照 全页": { ink: count(0,0,1414,800,ink) },
  };
}
const on = stats("out/frozen-hud-on.png"), off = stats("out/frozen-hud-off.png");
console.log("区域".padEnd(34) + "指标".padEnd(11) + "HUD开".padStart(8) + "HUD关".padStart(8) + "差".padStart(9));
for (const region of Object.keys(on)) for (const m of Object.keys(on[region])) {
  const a = on[region][m], b = off[region][m];
  console.log(region.padEnd(34) + m.padEnd(11) + String(a).padStart(8) + String(b).padStart(8) + String(b-a).padStart(9));
}