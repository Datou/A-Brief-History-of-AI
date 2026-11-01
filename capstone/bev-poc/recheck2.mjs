import { decodePNG } from "./pngstats.mjs";
function img(path) { const i = decodePNG(path); const ch=i.channels, W=i.w, d=i.data;
  if (d.length !== W*i.h*ch) throw new Error("不完整 "+path);
  return { W, H:i.h, ch, d, px:(x,y)=>{const k=(y*W+x)*ch;return [d[k],d[k+1],d[k+2]];} }; }
function diff(A,B,X0=0,Y0=0,X1=null,Y1=null,tol=8){ X1??=A.W; Y1??=A.H; let n=0,minX=1e9,maxX=-1,minY=1e9,maxY=-1;
  for(let y=Y0;y<Y1;y++)for(let x=X0;x<X1;x++){const p=A.px(x,y),q=B.px(x,y);
    if(Math.abs(p[0]-q[0])+Math.abs(p[1]-q[1])+Math.abs(p[2]-q[2])>tol){n++;if(x<minX)minX=x;if(x>maxX)maxX=x;if(y<minY)minY=y;if(y>maxY)maxY=y;}}
  return n?{n,bbox:[minX,minY,maxX,maxY]}:{n:0,bbox:null}; }
console.log("=== WebGL 可见时：同状态连拍的噪声底（正确步长）===");
const n1 = img("out/nf-1.png"), n2 = img("out/nf-2.png");
console.log("  nf-1 vs nf-2 (同状态连拍):", JSON.stringify(diff(n1,n2)));
console.log("\n=== WebGL 可见时：切 HUD 显隐 ===");
const A = img("out/ab-hud-on.png"), B = img("out/ab-hud-off.png");
const d = diff(A,B);
console.log("  变化:", d.n, " bbox:", JSON.stringify(d.bbox));
const inH = diff(A,B,1163,22,1387,279), outH = (()=>{let n=0;for(let y=0;y<A.H;y++)for(let x=0;x<A.W;x++){if(x>=1163&&x<1387&&y>=22&&y<279)continue;const p=A.px(x,y),q=B.px(x,y);if(Math.abs(p[0]-q[0])+Math.abs(p[1]-q[1])+Math.abs(p[2]-q[2])>8)n++;}return n;})();
console.log("  HUD 矩形内:", inH.n, " HUD 矩形外:", outH, "  (矩形内共", (1387-1163)*(279-22), "像素)");
// 矩形外的变化分布到哪去了？
if (outH) { const rows=[]; for(let gy=0;gy<8;gy++){let n=0;for(let y=gy*100;y<(gy+1)*100;y++)for(let x=0;x<A.W;x++){if(x>=1163&&x<1387&&y>=22&&y<279)continue;const p=A.px(x,y),q=B.px(x,y);if(Math.abs(p[0]-q[0])+Math.abs(p[1]-q[1])+Math.abs(p[2]-q[2])>8)n++;}rows.push("y "+(gy*100)+"-"+(gy*100+99)+": "+n);} console.log("  矩形外变化按 y 分布:", rows.join("  ")); }