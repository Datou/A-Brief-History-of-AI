// imgutil.mjs — 读 PNG 做区域分析的正确姿势。
// 教训：decodePNG 返回的是 {w,h,channels,data}，channels 对 colorType=2 的 PNG 是 3（RGB），
// 不是 4。任何按 (y*w+x)*4 索引的脚本都会读成"斜向错位的字节带"，而且越过缓冲区末尾时
// 静默返回 undefined —— 本次就是这样把"卡片消失"误判成"背景渐变 Bayer 抖动"的。
// 所以这里第一件事就是断言 data.length === w*h*channels。
import { decodePNG } from "./pngstats.mjs";

export function img(path) {
  const i = decodePNG(path);
  const ch = i.channels, W = i.w, d = i.data;
  if (d.length !== W * i.h * ch)
    throw new Error(`解码不完整 ${path}: ${d.length} != ${W * i.h * ch}`);
  return { W, H: i.h, ch, d, px: (x, y) => { const k = (y * W + x) * ch; return [d[k], d[k + 1], d[k + 2]]; } };
}
/** 区域计数：f(r,g,b) -> bool */
export function region(a, X0, Y0, X1, Y1, f) {
  let n = 0;
  for (let y = Y0; y < Y1; y++) for (let x = X0; x < X1; x++) if (f(...a.px(x, y))) n++;
  return n;
}
/** 逐像素差集；tol 是 |Δr|+|Δg|+|Δb| 阈值 */
export function diff(A, B, X0 = 0, Y0 = 0, X1 = null, Y1 = null, tol = 8) {
  X1 ??= A.W; Y1 ??= A.H;
  let n = 0, minX = 1e9, maxX = -1, minY = 1e9, maxY = -1;
  for (let y = Y0; y < Y1; y++) for (let x = X0; x < X1; x++) {
    const p = A.px(x, y), q = B.px(x, y);
    if (Math.abs(p[0] - q[0]) + Math.abs(p[1] - q[1]) + Math.abs(p[2] - q[2]) > tol) {
      n++; if (x < minX) minX = x; if (x > maxX) maxX = x; if (y < minY) minY = y; if (y > maxY) maxY = y;
    }
  }
  return n ? { n, bbox: [minX, minY, maxX, maxY] } : { n: 0, bbox: null };
}
export const ink     = (r,g,b) => (r+g+b)/3 < 200;
export const bright  = (r,g,b) => (r+g+b)/3 > 240;
export const mapFill = (r,g,b) => Math.abs(r-243)<=4 && Math.abs(g-244)<=4 && Math.abs(b-246)<=4;
export const roadGy  = (r,g,b) => Math.abs(r-208)<=9 && Math.abs(g-211)<=9 && Math.abs(b-216)<=9;
export const routeB  = (r,g,b) => Math.abs(r-62)<=32 && Math.abs(g-106)<=32 && Math.abs(b-225)<=32;