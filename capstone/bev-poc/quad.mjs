// quad.mjs — 四联图：左上 模拟器渲染(3D BEV 视角) | 右上 相机画面 | 左下 BEV | 右下 雷达点阵
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { Canvas, encodePNG } from "./png.mjs";
import { decodePNG } from "./pngstats.mjs";
import { LidarColliderSet, LidarSensor } from "../lidar-poc/lidar.js";

// 优先用从运行中模拟器导出的实时状态，保证四张图是同一个场景
let snap;
try { snap = JSON.parse(readFileSync("out/live-state.json", "utf8")); console.log("使用 live-state.json（模拟器实时状态）"); }
catch { snap = JSON.parse(readFileSync("out/snapshot.json", "utf8")); console.log("使用 snapshot.json（Node 仿真）"); }
const ego = snap.ego;
const H = ego.heading, COS = Math.cos(H), SIN = Math.sin(H);
const worldToEgo = (x, z) => { const dx = x - ego.x, dz = z - ego.z; return { right: dx*COS + dz*SIN, ahead: dx*SIN - dz*COS }; };
const hex2rgb = (h) => (h && h[0] === "#") ? [parseInt(h.slice(1,3),16), parseInt(h.slice(3,5),16), parseInt(h.slice(5,7),16)] : null;

function pointSegDist(px, pz, ax, az, bx, bz) {
  const vx=bx-ax, vz=bz-az, wx=px-ax, wz=pz-az, L=vx*vx+vz*vz;
  let t = L>0 ? (wx*vx+wz*vz)/L : 0; t = t<0?0:t>1?1:t;
  return Math.sqrt((px-(ax+vx*t))**2 + (pz-(az+vz*t))**2);
}
const nodeById = Object.fromEntries(snap.nodes.map((n) => [n.id, n]));
const roadSegs = [];
for (const ed of snap.edges) { const a=nodeById[ed.a], b=nodeById[ed.b]; if(!a||!b) continue;
  if (Math.sqrt(((a.x+b.x)/2-ego.x)**2+((a.z+b.z)/2-ego.z)**2) > 90) continue;
  roadSegs.push({ ax:a.x, az:a.z, bx:b.x, bz:b.z, half:ed.width/2 }); }
const buildings = snap.objects.filter(o=>o.type==="building").map((o,i)=>({x:o.x,z:o.z,width:o.width,depth:o.depth,height:o.height,heading:-(o.rotation||0),color:hex2rgb(o.color)||[150,156,168],gid:i}));
const trees = snap.objects.filter(o=>o.type==="tree").map((o,i)=>({x:o.x,z:o.z,r:1.3,height:o.height||6,gid:i,color:o.kind==="pine"?[58,110,74]:[86,146,96]}));
const actors = [...snap.traffic.map(v=>({...v,kind:"vehicle",color:hex2rgb(v.color)||[230,232,226]})), ...snap.pedestrians.map(v=>({...v,kind:"pedestrian",color:[190,110,210]}))];
const colliders = new LidarColliderSet();
colliders.addFootprint({x:0,z:0,width:900,depth:900,height:0.2,base:-0.2,tag:"ground"});
for (const b of buildings) colliders.addFootprint({x:b.x,z:b.z,width:b.width,depth:b.depth,height:b.height,heading:b.heading,tag:"bld"+b.gid});
for (const t of trees) colliders.addCylinder({x:t.x,z:t.z,radius:0.9,height:t.height,tag:"tree"+t.gid});
for (const a of actors) colliders.addFootprint({x:a.x,z:a.z,width:a.kind==="pedestrian"?0.6:a.width,depth:a.kind==="pedestrian"?0.6:a.depth,height:a.kind==="pedestrian"?1.7:1.5,heading:a.heading,tag:a.id});
const lidar = new LidarSensor({ channels:32, azimuthSamples:2048, range:80, mountHeight:1.75, mountAhead:1.2, verticalFovDeg:[-30,10] });
const scan = lidar.scan({ x:ego.x, z:ego.z, heading:H }, colliders);

function fillPoly(c, pts, color, alpha = 1) {
  const P = pts.filter(Boolean); if (P.length < 3) return;
  let minY=Infinity,maxY=-Infinity;
  for (const p of P) { if(p[1]<minY)minY=p[1]; if(p[1]>maxY)maxY=p[1]; }
  minY=Math.max(0,Math.floor(minY)); maxY=Math.min(c.h-1,Math.ceil(maxY));
  for (let y=minY;y<=maxY;y++) {
    const xs=[];
    for (let i=0;i<P.length;i++){ const a=P[i],b=P[(i+1)%P.length];
      if((a[1]<=y&&b[1]>y)||(b[1]<=y&&a[1]>y)) xs.push(a[0]+((y-a[1])*(b[0]-a[0]))/(b[1]-a[1])); }
    xs.sort((p,q)=>p-q);
    for (let k=0;k+1<xs.length;k+=2){ const x0=Math.max(0,Math.round(xs[k])),x1=Math.min(c.w-1,Math.round(xs[k+1]));
      for(let x=x0;x<=x1;x++){ if(alpha>=1) c.set(x,y,color); else c.blend(x,y,color,alpha); } }
  }
}
const PW = 640, PH = 420;
const EYE={right:0,ahead:-15,up:11}, TGT={right:0,ahead:9,up:0};
const fwd={right:TGT.right-EYE.right,ahead:TGT.ahead-EYE.ahead,up:TGT.up-EYE.up};
{ const n=Math.hypot(fwd.right,fwd.ahead,fwd.up); fwd.right/=n; fwd.ahead/=n; fwd.up/=n; }
let rv={right:fwd.ahead,ahead:-fwd.right,up:0}; { const n=Math.hypot(rv.right,rv.ahead)||1; rv.right/=n; rv.ahead/=n; }
const upv={right:rv.ahead*fwd.up, ahead:-rv.right*fwd.up, up:rv.right*fwd.ahead-rv.ahead*fwd.right};
const F = Math.min(PW,PH)/2/Math.tan((48*Math.PI)/360);
const pr = (p) => {
  const v={right:p.right-EYE.right,ahead:p.ahead-EYE.ahead,up:p.up-EYE.up};
  const z=v.right*fwd.right+v.ahead*fwd.ahead+v.up*fwd.up; if(z<=0.4) return null;
  const x=v.right*rv.right+v.ahead*rv.ahead, y=v.right*upv.right+v.ahead*upv.ahead+v.up*upv.up;
  return [PW/2+F*x/z, PH/2+20-F*y/z];
};
const volume = (c, cx, cz, w, l, h, heading, cols, alphaShadow = 0.18) => {
  const co=Math.cos(heading), si=Math.sin(heading);
  const pt=(dr,da,du)=>pr({right:cx+dr*co+da*si, ahead:cz+dr*si-da*co, up:du});
  const hw=w/2, hl=l/2;
  const b=[pt(-hw,-hl,0),pt(hw,-hl,0),pt(hw,hl,0),pt(-hw,hl,0)];
  const t=[pt(-hw,-hl,h),pt(hw,-hl,h),pt(hw,hl,h),pt(-hw,hl,h)];
  fillPoly(c,b,[110,120,132],alphaShadow);
  fillPoly(c,[b[0],b[1],t[1],t[0]],cols.s1);
  fillPoly(c,[b[1],b[2],t[2],t[1]],cols.s2);
  fillPoly(c,[b[2],b[3],t[3],t[2]],cols.s1);
  fillPoly(c,[b[3],b[0],t[0],t[3]],cols.s2);
  fillPoly(c,[t[0],t[1],t[2],t[3]],cols.top);
};
const GROUND = [[-25,-9],[25,-9],[25,25],[-25,25]].map(([r,a])=>pr({right:r,ahead:a,up:0}));
// 平视投影：视点在 LiDAR 安装位，水平朝前看（面板 4 用）
const EYE2 = { right: 0, ahead: 1.2, up: 1.75 }, TGT2 = { right: 0, ahead: 40, up: 1.75 };
const fwd2 = { right: 0, ahead: 1, up: 0 }, rv2 = { right: 1, ahead: 0, up: 0 }, upv2 = { right: 0, ahead: 0, up: 1 };
// 前向方向随自车朝向：世界 -> ego 已转换，所以这里直接用 ego 帧的水平前方
const F2 = Math.min(PW, PH) / 2 / Math.tan((100 * Math.PI) / 360);
const prFP = (p) => {
  const v = { right: p.right - EYE2.right, ahead: p.ahead - EYE2.ahead, up: p.up - EYE2.up };
  const z = v.ahead;                                  // 水平前视：深度 = ahead
  if (z <= 0.4) return null;
  return [PW / 2 + (F2 * v.right) / z, PH / 2 + 20 - (F2 * v.up) / z];
};

// ===== 左上：模拟器渲染（3D BEV 视角，彩色，真值物体）=====
const sim = new Canvas(PW, PH, [255,255,255]);
sim.text(10,4,"1 SIMULATOR RENDER (3D BEV VIEW)",[30,34,40],2);
sim.text(10,34,"GROUND TRUTH WORLD, COLOURS AS IN SIMULATOR",[140,148,158],1);
fillPoly(sim, GROUND, [214,232,246]);
for (const s of roadSegs) { const A=worldToEgo(s.ax,s.az), B=worldToEgo(s.bx,s.bz);
  const dx=B.right-A.right, da=B.ahead-A.ahead, L=Math.hypot(dx,da)||1, nx=-da/L, na=dx/L, ux=dx/L, ua=da/L;
  const q=[[s.half,0],[s.half,L],[-s.half,L],[-s.half,0]].map(([o,t])=>pr({right:A.right+ux*t+nx*o,ahead:A.ahead+ua*t+na*o,up:0.02}));
  fillPoly(sim,q,[104,106,110]);
  const mk=(off,from,to,wd)=>{ const qq=[[off+wd/2,from],[off+wd/2,to],[off-wd/2,to],[off-wd/2,from]].map(([o,t])=>pr({right:A.right+ux*t+nx*o,ahead:A.ahead+ua*t+na*o,up:0.03})); fillPoly(sim,qq,[250,250,246]); };
  mk(s.half-0.25,0,L,0.25); mk(-s.half+0.25,0,L,0.25); for(let d=0;d<L;d+=5) mk(0,d,Math.min(d+2,L),0.2);
}
{ const items=[];
  for (const b of buildings){ const e=worldToEgo(b.x,b.z); if(Math.hypot(e.right,e.ahead)>32) continue; items.push({t:"b",e,o:b,h:Math.min(b.height,22)}); }
  for (const t of trees){ const e=worldToEgo(t.x,t.z); if(Math.hypot(e.right,e.ahead)>28) continue; items.push({t:"t",e,o:t,h:t.height}); }
  for (const a of actors){ const e=worldToEgo(a.x,a.z); if(Math.hypot(e.right,e.ahead)>28) continue; items.push({t:"a",e,o:a,h:a.kind==="pedestrian"?1.7:1.5}); }
  items.sort((p,q)=>(q.e.ahead+q.e.right)-(p.e.ahead+p.e.right));
  for (const it of items) {
    if (it.t==="b") volume(sim,it.e.right,it.e.ahead,it.o.width,it.o.depth,it.h,it.o.heading,{top:it.o.color.map(v=>Math.min(255,v*1.3)),s1:it.o.color,s2:it.o.color.map(v=>v*0.8)});
    else if (it.t==="t") volume(sim,it.e.right,it.e.ahead,2.4,2.4,it.h,0,{top:it.o.color.map(v=>Math.min(255,v*1.3)),s1:it.o.color,s2:it.o.color.map(v=>v*0.75)});
    else if (it.o.kind==="vehicle") volume(sim,it.e.right,it.e.ahead,it.o.width,it.o.depth,1.5,it.o.heading,{top:it.o.color.map(v=>Math.min(255,v*1.15)),s1:it.o.color,s2:it.o.color.map(v=>v*0.78)});
    else volume(sim,it.e.right,it.e.ahead,0.6,0.6,1.7,0,{top:[200,140,220],s1:[176,116,196],s2:[150,98,170]});
  }
  volume(sim,0,0,1.9,4.75,1.45,0,{top:[236,240,246],s1:[24,28,34],s2:[18,22,28]});
  // 面板 1 用【模拟器渲染器自己出的帧】覆盖（capture-sim.mjs 抓的），不用光线投射
  try {
    const cap = decodePNG("out/p1-simulator.png");
    const sc2 = Math.min((PW - 20) / cap.w, (PH - 72) / cap.h);
    const dw = Math.round(cap.w * sc2), dh = Math.round(cap.h * sc2);
    const ox = Math.round((PW - dw) / 2), oy = 52;
    for (let y = 0; y < dh; y++) for (let x = 0; x < dw; x++) {
      const sxp = Math.floor(x / sc2), syp = Math.floor(y / sc2);
      const i = (syp * cap.w + sxp) * cap.channels;
      sim.set(ox + x, oy + y, [cap.data[i], cap.data[i + 1], cap.data[i + 2]]);
    }
    sim.rect(0, 0, PW, 46, [255, 255, 255]);
    sim.text(10, 4, "1 SIMULATOR RENDER", [30, 34, 40], 2);
    sim.text(10, 34, "SOURCE: SIMULATOR OWN RENDERER, CHASE VIEW, SAME POSE", [140, 148, 158], 1);
    sim.rect(0, PH - 22, PW, 22, [255, 255, 255]);
    sim.text(10, PH - 16, "CAPTURED FROM THE RUNNING SIMULATOR", [150, 158, 168], 1);
  } catch (err) {
    sim.text(10, PH - 16, "CAPTURE MISSING - RUN capture-sim.mjs FIRST", [210, 120, 70], 1);
  }
}
// ===== 右上：相机画面 =====
const CAM={hfovDeg:90,mountHeight:1.4,mountAhead:1.2};
const cW=640,cH=360; const fc=cW/2/Math.tan((CAM.hfovDeg*Math.PI)/360);
const camX=ego.x+CAM.mountAhead*SIN, camZ=ego.z-CAM.mountAhead*COS;
const camP = new Canvas(PW,PH,[255,255,255]);
const camBuf = new Uint8Array(cW*cH*3);
camP.text(10,4,"2 CAMERA VIEW (PERSPECTIVE, COLOUR)",[30,34,40],2);
camP.text(10,34,`640x360 EQUIV | 90 DEG FOV | MOUNT ${CAM.mountHeight}M`,[140,148,158],1);
for (let py=0;py<cH;py++) for (let px=0;px<cW;px++) {
  const u=px-cW/2, v=py-cH/2, rr=u/fc, uu=-v/fc, aa=1;
  const n=Math.sqrt(rr*rr+uu*uu+aa*aa), er=rr/n, eu=uu/n, ea=aa/n;
  const dx=er*COS+ea*SIN, dz=er*SIN-ea*COS;
  const t=colliders.scanRay(camX,CAM.mountHeight,camZ,dx,eu,dz,0.3,150);
  let col;
  if (t<0) { const k=py/cH; col=[150+60*(1-k),178+50*(1-k),214+30*(1-k)]; }
  else { const tag=colliders._bestTag; const hx=camX+t*dx, hz=camZ+t*dz;
    if (tag==="ground") { let d=Infinity; for(const s of roadSegs){const dd=pointSegDist(hx,hz,s.ax,s.az,s.bx,s.bz); if(dd<d)d=dd;}
      const sh=1-Math.min(0.45,t/180);
      col = d<=0.3 ? [242*sh,242*sh,236*sh] : d<=6.0 ? [104*sh,106*sh,110*sh] : [150*sh,148*sh,142*sh]; }
    else { const base = tag.startsWith("bld") ? buildings[+tag.slice(3)].color : tag.startsWith("tree") ? trees[+tag.slice(4)].color : (actors.find(a=>a.id===tag)||{color:[200,200,200]}).color;
      const sh=1-Math.min(0.4,t/220); col=[base[0]*sh,base[1]*sh,base[2]*sh]; } }
  camP.set(Math.round(px*PW/cW), 52+Math.round(py*(PH-60)/cH), col);
  const i3=(py*cW+px)*3; camBuf[i3]=col[0]; camBuf[i3+1]=col[1]; camBuf[i3+2]=col[2];
}
// ---- 相机图像 -> 车道线地面点（IPM；符号修正过：地面在图像下半部 v>0）----
const lanePts = [];
for (let py = 0; py < cH; py++) for (let px = 0; px < cW; px++) {
  const i3 = (py * cW + px) * 3;
  const L0 = 0.299 * camBuf[i3] + 0.587 * camBuf[i3 + 1] + 0.114 * camBuf[i3 + 2];
  if (L0 < 225) continue;                                   // 只取白色标线
  const u = px - cW / 2, v = py - cH / 2;
  if (v <= 1) continue;
  const aheadOff = (CAM.mountHeight * fc) / v;
  const ahead = aheadOff + CAM.mountAhead, right = (u / fc) * aheadOff;
  if (Math.abs(right) > 22 || ahead < 1 || ahead > 22) continue;
  lanePts.push({ right, ahead });
}
console.log(`相机检出车道线地面点 ${lanePts.length} 个（来自图像像素，不是地图）`);

// 面板 2 的显示改用【模拟器真实渲染的驾驶员视角】，覆盖掉光线投射
try {
  const cap2 = decodePNG("out/p2-driver.png");
  const sc3 = Math.min((PW - 20) / cap2.w, (PH - 72) / cap2.h);
  const dw2 = Math.round(cap2.w * sc3), dh2 = Math.round(cap2.h * sc3);
  const ox2 = Math.round((PW - dw2) / 2), oy2 = 52;
  for (let y = 0; y < dh2; y++) for (let x = 0; x < dw2; x++) {
    const sxp = Math.floor(x / sc3), syp = Math.floor(y / sc3);
    const i = (syp * cap2.w + sxp) * cap2.channels;
    camP.set(ox2 + x, oy2 + y, [cap2.data[i], cap2.data[i + 1], cap2.data[i + 2]]);
  }
} catch (err) { camP.text(10, PH - 16, "RUN capture-live.mjs FIRST", [210, 120, 70], 1); }
camP.rect(0, 0, PW, 46, [255, 255, 255]);
camP.text(10, 4, "2 CAMERA (SIMULATOR DRIVER VIEW)", [30, 34, 40], 2);
camP.text(10, 34, "REAL RENDER FROM THE RUNNING SIMULATOR", [140, 148, 158], 1);

// ===== 左下：BEV =====
const bev = new Canvas(PW,PH,[255,255,255]);
bev.text(10,4,"3 BEV (MONOCHROME)",[30,34,40],2);
bev.text(10,34,"LANE LINES FROM CAMERA IMAGE | OBJECTS FROM LiDAR | EGO BLACK",[140,148,158],1);
fillPoly(bev, GROUND, [234,236,240]);
for (const s of roadSegs) { const A=worldToEgo(s.ax,s.az), B=worldToEgo(s.bx,s.bz);
  const dx=B.right-A.right, da=B.ahead-A.ahead, L=Math.hypot(dx,da)||1, nx=-da/L, na=dx/L, ux=dx/L, ua=da/L;
  const mk = () => {};   // 地图车道线已弃用
  // 车道线来自相机图像检测（IPM 反投影）
  for (const p of lanePts) {
    const q = [[0.12,0.12],[-0.12,0.12],[-0.12,-0.12],[0.12,-0.12]].map(([dr,da]) => pr({ right: p.right+dr, ahead: p.ahead+da, up: 0.03 }));
    fillPoly(bev, q, [253,253,253]);
  }
  mk(s.half-0.25,0,L,0.25); mk(-s.half+0.25,0,L,0.25); for(let d=0;d<L;d+=5) mk(0,d,Math.min(d+2,L),0.2);
}
const CELL=0.25, RR=25, NI=Math.round((RR*2)/CELL);   // 细化到 0.25m，细长物体才有足够格数
const colMax=new Float32Array(NI*NI).fill(-99), colN=new Int16Array(NI*NI);
for (const p of scan.points) { if (p.up <= -1.45) continue;
  if (Math.hypot(p.right,p.ahead) > 30) continue;
  const ci=Math.floor((p.right+RR)/CELL), cj=Math.floor((RR-p.ahead)/CELL);
  if(ci<0||cj<0||ci>=NI||cj>=NI) continue;
  const k=cj*NI+ci; if(p.up>colMax[k])colMax[k]=p.up; colN[k]++; }
const LOW=[],HIGH=[];
for (let cj=0;cj<NI;cj++) for (let ci=0;ci<NI;ci++){ const k=cj*NI+ci; if(!colN[k]) continue;
  const right=-RR+CELL*(ci+0.5), ahead=RR-CELL*(cj+0.5);
  if (Math.hypot(right,ahead)>30) continue;
  (colMax[k]>0.75?HIGH:LOW).push({right,ahead}); }
function comps(cells, eps) {
  // 桶大小用网格尺寸（不是 eps）：否则同桶多个格子会互相覆盖，细长物体的连通性会被破坏
  const B = 0.25, R2 = Math.ceil(eps / B);
  const buckets = new Map();
  cells.forEach((c2, i) => {
    const k = Math.round(c2.right / B) + "," + Math.round(c2.ahead / B);
    let a = buckets.get(k); if (!a) { a = []; buckets.set(k, a); } a.push(i);
  });
  const seen = new Int8Array(cells.length), out = [];
  for (let i = 0; i < cells.length; i++) {
    if (seen[i]) continue;
    const st = [i]; seen[i] = 1;
    let minR = Infinity, maxR = -Infinity, minA = Infinity, maxA = -Infinity, n = 0;
    while (st.length) {
      const j = st.pop(), c2 = cells[j]; n++;
      if (c2.right < minR) minR = c2.right; if (c2.right > maxR) maxR = c2.right;
      if (c2.ahead < minA) minA = c2.ahead; if (c2.ahead > maxA) maxA = c2.ahead;
      const cx = Math.round(c2.right / B), cy = Math.round(c2.ahead / B);
      for (let dx = -R2; dx <= R2; dx++) for (let dy = -R2; dy <= R2; dy++) {
        const arr = buckets.get((cx + dx) + "," + (cy + dy)); if (!arr) continue;
        for (const m of arr) {
          if (seen[m]) continue;
          if (Math.hypot(cells[m].right - c2.right, cells[m].ahead - c2.ahead) <= eps) { seen[m] = 1; st.push(m); }
        }
      }
    }
    out.push({ right: (minR + maxR) / 2, ahead: (minA + maxA) / 2, w: maxR - minR + CELL, l: maxA - minA + CELL, n });
  }
  return out;
}
const bld = comps(HIGH,0.7).filter(b=>b.w*b.l>4 && b.n>=8);
const lowAll = comps(LOW,0.55).filter(b=>b.n>=3);   // 门槛从 5 格降到 3 格：摩托车点数少
const veh = lowAll.filter(b=>b.l>=1.1&&b.l<=9&&b.w>=0.5&&b.w<=3.4);   // 放宽，摩托车 0.8x2.3 才算得进来
const ped = lowAll.filter(b=>b.l<1.1&&b.w<0.9);
for (const b of bld) volume(bev,b.right,b.ahead,b.w,b.l,7,0,{top:[246,247,249],s1:[222,225,230],s2:[204,208,214]});
for (const v of veh) volume(bev,v.right,v.ahead,v.w,v.l,1.5,0,{top:[182,188,196],s1:[146,152,160],s2:[128,134,142]});
for (const p of ped) volume(bev,p.right,p.ahead,0.6,0.6,1.7,0,{top:[100,104,112],s1:[74,78,84],s2:[60,64,70]});
volume(bev,0,0,1.9,4.75,1.45,0,{top:[20,22,26],s1:[26,30,36],s2:[16,18,22]});
bev.text(10,PH-16,`BUILDINGS ${bld.length} | VEHICLES ${veh.length} | PEDESTRIANS ${ped.length}`,[150,158,168],1);

// ===== 右下：雷达点阵（细点云 + 深色底，按高度着色）=====
const lid = new Canvas(PW, PH, [12, 16, 32]);                 // 深蓝黑底（对齐参考图）
lid.text(10,4,"4 LIDAR POINT CLOUD (LEVEL / FIRST-PERSON)",[220,228,240],2);
lid.text(10,34,`VIEWED FROM THE SENSOR, LOOKING FORWARD | COLOUR = HEIGHT`,[150,168,196],1);
// 用与左上/BEV 同一套投影，但把点画成细点（不是格子），并按高度着色
const hcol = (hgt) => {                                       // 0m 深蓝 -> 1m 青 -> 2m 黄 -> 4m 红
  const t = Math.max(0, Math.min(1, hgt / 4));
  if (t < 0.5) { const k = t / 0.5; return [30 + 40*k, 90 + 150*k, 230 - 40*k]; }
  const k = (t - 0.5) / 0.5; return [70 + 180*k, 240 - 140*k, 190 - 150*k];
};
lid.text(10, PH-40, "+4M",[236,120,110],1);
lid.rect(46, PH-40, 10, 8, [236,120,110]);
lid.text(70, PH-40, "+2M",[230,220,90],1);
lid.rect(106, PH-40, 10, 8, [226,196,80]);
lid.text(130, PH-40, "+1M",[120,220,170],1);
lid.rect(166, PH-40, 10, 8, [130,200,150]);
lid.text(190, PH-40, "GROUND",[70,140,220],1);
lid.rect(238, PH-40, 10, 8, [50,150,210]);
// 地面参考网格（很暗，给深度参照）
for (let g = -25; g <= 25; g += 5) {
  const seg = (p0,p1)=>{ const A=prFP(p0),B=prFP(p1); if(!A||!B) return; const n=Math.ceil(Math.hypot(B[0]-A[0],B[1]-A[1]));
    for(let i=0;i<=n;i++){ const tt=i/n; const X=Math.round(A[0]+(B[0]-A[0])*tt), Y=Math.round(A[1]+(B[1]-A[1])*tt);
      if (X>=0&&Y>=56&&X<PW&&Y<PH-46) lid.blend(X,Y,[70,110,170],0.45); } };
  seg({right:g,ahead:-9,up:0.01},{right:g,ahead:25,up:0.01});
  seg({right:-25,ahead:g,up:0.01},{right:25,ahead:g,up:0.01});
}
// 点云
let drawn = 0;
for (const p of scan.points) {
  const hgt = p.up + 1.75;                                   // 离地高度
  const s2 = prFP({ right: p.right, ahead: p.ahead, up: hgt });
  if (!s2) continue;
  const X = Math.round(s2[0]), Y = Math.round(s2[1]);
  if (X < 0 || Y < 56 || X >= PW || Y >= PH - 46) continue;
  const col = hcol(hgt);
  lid.set(X, Y, col);
  if (hgt > 0.35) { for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) lid.set(X + dx, Y + dy, col); }   // 立起来的物体画粗，避免淹没
  drawn++;
}
lid.text(10, PH-22, `${drawn} POINTS PLOTTED | DARK GROUND = RAW SENSOR RETURNS`,[150,168,196],1);
mkdirSync("out",{recursive:true});
const comp = new Canvas(PW*2+36, PH*2+52, [255,255,255]);
comp.text(12,8,"DRIVING ARENA | 1 SIMULATOR RENDER  ·  2 CAMERA  ·  3 BEV  ·  4 LIDAR",[30,34,40],1);
comp.blit(sim,12,44);
comp.blit(camP,PW+24,44);
comp.blit(bev,12,PH+50);
comp.blit(lid,PW+24,PH+50);
writeFileSync("out/q-sim.png",encodePNG(sim.w,sim.h,sim.data));
writeFileSync("out/q-camera.png",encodePNG(camP.w,camP.h,camP.data));
writeFileSync("out/q-bev.png",encodePNG(bev.w,bev.h,bev.data));
writeFileSync("out/q-lidar.png",encodePNG(lid.w,lid.h,lid.data));
writeFileSync("out/q-quad.png",encodePNG(comp.w,comp.h,comp.data));
console.log(`BEV: 建筑 ${bld.length} 车辆 ${veh.length} 行人 ${ped.length} | 点云 ${scan.points.length}`);
for (const v of veh) console.log(`   检出车辆: right ${v.right.toFixed(1).padStart(6)} ahead ${v.ahead.toFixed(1).padStart(6)}  ${v.w.toFixed(1)}x${v.l.toFixed(1)}m  (${v.n} 格)`);
for (const p of ped) console.log(`   检出行人: right ${p.right.toFixed(1).padStart(6)} ahead ${p.ahead.toFixed(1).padStart(6)}  ${p.w.toFixed(1)}x${p.l.toFixed(1)}m`);
console.log("写出: out/q-quad.png (+ q-sim/q-camera/q-bev/q-lidar)");
