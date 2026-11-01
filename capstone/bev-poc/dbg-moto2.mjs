import { readFileSync } from "node:fs";
import { LidarColliderSet, LidarSensor } from "../lidar-poc/lidar.js";
const snap = JSON.parse(readFileSync("out/live-state.json","utf8"));
const ego = snap.ego, H = ego.heading, COS=Math.cos(H), SIN=Math.sin(H);
const worldToEgo=(x,z)=>{const dx=x-ego.x,dz=z-ego.z;return{right:dx*COS+dz*SIN,ahead:dx*SIN-dz*COS};};
const actors=[...snap.traffic.map(v=>({...v,kind:"vehicle"})),...snap.pedestrians.map(v=>({...v,kind:"pedestrian"}))];
const blds=snap.objects.filter(o=>o.type==="building"), trs=snap.objects.filter(o=>o.type==="tree");
const col=new LidarColliderSet();
col.addFootprint({x:0,z:0,width:900,depth:900,height:0.2,base:-0.2,tag:"ground"});
blds.forEach((b,i)=>col.addFootprint({x:b.x,z:b.z,width:b.width,depth:b.depth,height:b.height,heading:-(b.rotation||0),tag:"bld"+i}));
trs.forEach((t,i)=>col.addCylinder({x:t.x,z:t.z,radius:0.9,height:t.height||6,tag:"tree"+i}));
for(const a of actors) col.addFootprint({x:a.x,z:a.z,width:a.kind==="pedestrian"?0.6:a.width,depth:a.kind==="pedestrian"?0.6:a.depth,height:a.kind==="pedestrian"?1.7:1.5,heading:a.heading,tag:a.id});
const lidar=new LidarSensor({channels:32,azimuthSamples:2048,range:80,mountHeight:1.75,mountAhead:1.2,verticalFovDeg:[-30,10]});
const scan=lidar.scan({x:ego.x,z:ego.z,heading:H},col);
const moto=snap.traffic.find(v=>v.type==="motorcycle");
const e=worldToEgo(moto.x,moto.z);
console.log(`摩托车 ${moto.id} ego帧 right ${e.right.toFixed(2)} ahead ${e.ahead.toFixed(2)} 尺寸 ${moto.width}x${moto.depth}`);
const near=scan.points.filter(p=>Math.abs(p.right-e.right)<1.2 && Math.abs(p.ahead-e.ahead)<2.0);
console.log(`该区域回波 ${near.length} 个`);
const ups=near.map(p=>p.up).sort((a,b)=>a-b);
if(ups.length) console.log(`  up 范围 ${ups[0].toFixed(2)} .. ${ups[ups.length-1].toFixed(2)}（离地 ${(ups[0]+1.75).toFixed(2)} .. ${(ups[ups.length-1]+1.75).toFixed(2)} m）`);
const th={}; for(const p of near) th[p.tag]=(th[p.tag]||0)+1;
console.log("  回波来源:", JSON.stringify(th));
// 复刻 quad.mjs 的分类
const CELL=0.25, RR=25, NI=Math.round((RR*2)/CELL);
const colMax=new Float32Array(NI*NI).fill(-99), colN=new Int16Array(NI*NI);
for(const p of scan.points){ if(p.up<=-1.45) continue; if(Math.hypot(p.right,p.ahead)>30) continue;
  const ci=Math.floor((p.right+RR)/CELL), cj=Math.floor((RR-p.ahead)/CELL);
  if(ci<0||cj<0||ci>=NI||cj>=NI) continue; const k=cj*NI+ci;
  if(p.up>colMax[k])colMax[k]=p.up; colN[k]++; }
let lowN=0, highN=0, noneN=0;
for(const p of near){ const ci=Math.floor((p.right+RR)/CELL), cj=Math.floor((RR-p.ahead)/CELL);
  if(ci<0||cj<0||ci>=NI||cj>=NI){noneN++;continue;}
  const k=cj*NI+ci;
  if(colMax[k]>0.75) highN++; else lowN++; }
console.log(`  这些点落在: LOW(车/人) ${lowN}  HIGH(建筑/树) ${highN}  网格外 ${noneN}`);
// 该列的 colMax 分布
let suspicious=0;
for(const p of near){ const ci=Math.floor((p.right+RR)/CELL), cj=Math.floor((RR-p.ahead)/CELL);
  if(ci<0||cj<0||ci>=NI||cj>=NI) continue; const k=cj*NI+ci;
  if(colMax[k]>0.75) suspicious++; }
console.log(`  被判成"高结构"的点数 ${suspicious}（若接近总数，说明同列里有更高的东西）`);