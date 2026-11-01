import { decodePNG } from "./pngstats.mjs";

// 右上角平台导航 HUD 所在区域
const X0 = 1150, Y0 = 10, X1 = 1410, Y1 = 320;
function region(path) {
  const img = decodePNG(path);              // { w, h, data } 或 {pixels} —— 探测字段
  const d = img.data || img.pixels || img.rgba;
  const W = img.w ?? img.width, H = img.h ?? img.height;
  const px = (x, y) => { const k = (y * W + x) * 4; return [d[k], d[k+1], d[k+2]]; };
  const near = (r,g,b,t,tol) => Math.abs(r-t[0])<=tol && Math.abs(g-t[1])<=tol && Math.abs(b-t[2])<=tol;
  let card=0, mapBg=0, mapRoad=0, route=0, dark=0, total=0;
  for (let y = Y0; y < Math.min(Y1, H); y++) for (let x = X0; x < Math.min(X1, W); x++) {
    const [r,g,b] = px(x,y); total++;
    if (near(r,g,b,[243,244,246],3) || (r>248&&g>248&&b>248)) card++;   // 玻璃卡片/地图底色
    if (near(r,g,b,[243,244,246],3)) mapBg++;
    if (near(r,g,b,[208,211,216],8)) mapRoad++;
    if (near(r,g,b,[62,106,225],26)) route++;
    if (r<120&&g<120&&b<120) dark++;
  }
  const pct = (n) => +(100*n/total).toFixed(2);
  return { file: path.split(/[\\/]/).pop(), size: [W,H], total,
    glassOrMapBg: card, glassOrMapBg_pct: pct(card),
    minimapBg: mapBg, minimapRoadGray: mapRoad, minimapRouteBlue: route, darkText: dark, darkText_pct: pct(dark) };
}
console.log("改动前 (带右上角导航 HUD):"); console.log(JSON.stringify(region("out/verify-navi.png"), null, 1));
console.log("\n改动后 (已隐藏 .navigation-hud):"); console.log(JSON.stringify(region("out/verify-navi2.png"), null, 1));