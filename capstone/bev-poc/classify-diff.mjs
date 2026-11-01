import { decodePNG } from "./pngstats.mjs";
function stats(path) {
  const A = decodePNG(path), d = A.data, W = 1414;
  const px = (x,y) => { const k=(y*W+x)*4; return [d[k],d[k+1],d[k+2]]; };
  const count = (X0,Y0,X1,Y1,f) => { let n=0; for(let y=Y0;y<Y1;y++)for(let x=X0;x<X1;x++) if(f(...px(x,y))) n++; return n; };
  const dark  = (r,g,b) => r<120 && g<120 && b<120;
  const routeB= (r,g,b) => Math.abs(r-62)<=30 && Math.abs(g-106)<=30 && Math.abs(b-225)<=30;
  const roadGy= (r,g,b) => Math.abs(r-208)<=8 && Math.abs(g-211)<=8 && Math.abs(b-216)<=8;
  const carGy = (r,g,b) => Math.abs(r-129)<=8 && Math.abs(g-133)<=8 && Math.abs(b-141)<=8;
  return {
    "导航卡片(1163,22,1387,87)":   { dark: count(1163,22,1387,87, dark) },
    "小地图(1207,97,1387,279)":    { dark: count(1207,97,1387,279,dark), routeBlue: count(1207,97,1387,279,routeB), roadGray: count(1207,97,1387,279,roadGy), carGray: count(1207,97,1387,279,carGy) },
    "整个右侧(x>1100)":            { dark: count(1100,0,1414,800,dark), routeBlue: count(1100,0,1414,800,routeB) },
    "对照:topbar(27,22,355,70)":   { dark: count(27,22,355,70,dark) },
    "对照:底部HUD(344,707,1070,783)":{ dark: count(344,707,1070,783,dark) },
    "对照:整页":                   { dark: count(0,0,1414,800,dark) },
  };
}
const on = stats("out/frozen-hud-on.png"), off = stats("out/frozen-hud-off.png");
console.log("区域".padEnd(32) + "指标".padEnd(12) + "HUD开".padStart(9) + "HUD关".padStart(9) + "  差");
for (const region of Object.keys(on)) {
  for (const metric of Object.keys(on[region])) {
    const a = on[region][metric], b = off[region][metric];
    console.log(region.padEnd(32) + metric.padEnd(12) + String(a).padStart(9) + String(b).padStart(9) + String(b-a).padStart(7));
  }
}