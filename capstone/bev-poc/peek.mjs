import { decodePNG } from "./pngstats.mjs";
const path = process.argv[2];
const { w, h, channels, data } = decodePNG(path);
const px = (x,y) => { const i=(y*w+x)*channels; return [data[i],data[i+1],data[i+2]]; };
const lum = (c) => 0.299*c[0]+0.587*c[1]+0.114*c[2];
const hex = (c) => "#"+c.map(v=>Math.round(v).toString(16).padStart(2,"0")).join("");
console.log(`\n===== ${path}  ${w}x${h} =====`);
const cnt=new Map();
for (let y=0;y<h;y+=2) for (let x=0;x<w;x+=2){ const c=px(x,y); const k=((c[0]>>3)<<10)|((c[1]>>3)<<5)|(c[2]>>3);
  const e=cnt.get(k)||{n:0,r:0,g:0,b:0}; e.n++; e.r+=c[0]; e.g+=c[1]; e.b+=c[2]; cnt.set(k,e); }
const tot=[...cnt.values()].reduce((s,e)=>s+e.n,0);
console.log("主要颜色:");
for (const e of [...cnt.values()].sort((a,b)=>b.n-a.n).slice(0,10))
  console.log(`  ${hex([e.r/e.n,e.g/e.n,e.b/e.n])}  ${(100*e.n/tot).toFixed(1)}%`);
let dark=0,mid=0,light=0;
for (let y=0;y<h;y+=3) for (let x=0;x<w;x+=3){ const L=lum(px(x,y)); if(L<85)dark++; else if(L<170)mid++; else light++; }
const t2=dark+mid+light;
console.log(`亮度: 暗 ${(100*dark/t2).toFixed(0)}%  中 ${(100*mid/t2).toFixed(0)}%  亮 ${(100*light/t2).toFixed(0)}%`);
const CW=52, CH=18, LV=" .:-=+*#%@";
console.log("亮度分布图（上=图顶）:");
for (let cy=0;cy<CH;cy++){ let line="  ";
  for (let cx=0;cx<CW;cx++){ const x0=Math.floor(cx*w/CW),x1=Math.max(x0+1,Math.floor((cx+1)*w/CW));
    const y0=Math.floor(cy*h/CH),y1=Math.max(y0+1,Math.floor((cy+1)*h/CH));
    let s=0,n=0; for(let y=y0;y<y1;y+=2) for(let x=x0;x<x1;x+=2){ s+=lum(px(x,y)); n++; }
    line += LV[Math.min(9,Math.floor((255-s/n)/25.6))]; }
  console.log(line); }
console.log("边缘密度（# 结构多，空 平坦）:");
for (let cy=0;cy<CH;cy++){ let line="  ";
  for (let cx=0;cx<CW;cx++){ const x0=Math.max(1,Math.floor(cx*w/CW)),x1=Math.min(w-2,Math.floor((cx+1)*w/CW));
    const y0=Math.max(1,Math.floor(cy*h/CH)),y1=Math.min(h-2,Math.floor((cy+1)*h/CH));
    let sg=0,n=0; for(let y=y0;y<y1;y+=2) for(let x=x0;x<x1;x+=2){
      const g=Math.abs(lum(px(x+1,y))-lum(px(x-1,y)))+Math.abs(lum(px(x,y+1))-lum(px(x,y-1)));
      if(g>28)sg++; n++; }
    line += sg>n*0.15?"#":sg>n*0.05?".":" "; }
  console.log(line); }