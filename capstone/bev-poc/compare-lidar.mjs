import { readFileSync } from "node:fs";
import { LidarColliderSet, LidarSensor } from "../lidar-poc/lidar.js";
const snap = JSON.parse(readFileSync("out/live-state.json","utf8"));
const ego = snap.ego, H=ego.heading, COS=Math.cos(H), SIN=Math.sin(H);
const w2e=(x,z)=>{const dx=x-ego.x,dz=z-ego.z;return{right:dx*COS+dz*SIN,ahead:dx*SIN-dz*COS};};
const blds=snap.objects.filter(o=>o.type==="building"), trs=snap.objects.filter(o=>o.type==="tree");
const actors=[...snap.traffic.map(v=>({...v,kind:"vehicle"})),...snap.pedestrians.map(v=>({...v,kind:"pedestrian"}))];
const col=new LidarColliderSet();
col.addFootprint({x:0,z:0,width:1500,depth:1500,height:0.2,base:-0.2,tag:"ground"});
blds.forEach((b,i)=>col.addFootprint({x:b.x,z:b.z,width:b.width,depth:b.depth,height:b.height,heading:-(b.rotation||0),tag:"bld"+i}));
trs.forEach((t,i)=>col.addCylinder({x:t.x,z:t.z,radius:0.9,height:t.height||6,tag:"tree"+i}));
for(const a of actors) col.addFootprint({x:a.x,z:a.z,width:a.kind==="pedestrian"?0.6:a.width,depth:a.kind==="pedestrian"?0.6:a.depth,height:a.kind==="pedestrian"?1.7:1.5,heading:a.heading,tag:a.id});
const COMMON={azimuthSamples:1024,range:60,mountHeight:1.75,mountAhead:1.2};
function run(cfg){ const s=new LidarSensor({...COMMON,...cfg}); const t0=performance.now();
  const pts=cfg.parts ? cfg.parts.flatMap(p=>new LidarSensor({...COMMON,...p}).scan({x:ego.x,z:ego.z,heading:H},col).points)
                      : s.scan({x:ego.x,z:ego.z,heading:H},col).points;
  const ms=performance.now()-t0; const by={}; for(const p of pts) by[p.tag]=(by[p.tag]||0)+1; return {pts,ms,by}; }
const cfg32={channels:32,verticalFovDeg:[-30,10]};
const cfg128u={channels:128,verticalFovDeg:[-30,10]};
const cfg128n={parts:[{channels:96,verticalFovDeg:[-14,4]},{channels:32,verticalFovDeg:[-30,10]}]};
const R32=run(cfg32), R128U=run(cfg128u), R128N=run(cfg128n);
const vs=(span,ch)=> (span/(ch-1));
console.log("垂直角分辨率对比:");
console.log(`  32 线均匀       ${vs(40,32).toFixed(2)}° 全视场`);
console.log(`  128 线均匀      ${vs(40,128).toFixed(2)}° 全视场`);
console.log(`  128 线中心加密  中心 ${vs(18,96).toFixed(2)}°（-14°~+4°）/ 外围 ${vs(40,32).toFixed(2)}°`);
console.log("\n每个物体的实际回波数（tag 精确归属）:");
console.log("  物体           距离    32线   128线均匀  128线中心加密   提升");
const rows=[...snap.traffic.map(v=>({id:v.id,d:Math.hypot(...Object.values(w2e(v.x,v.z)))})),
            ...snap.pedestrians.map(v=>({id:v.id,d:Math.hypot(...Object.values(w2e(v.x,v.z)))}))];
rows.sort((a,b)=>a.d-b.d);
for(const r of rows){
  const a=R32.by[r.id]||0, b=R128U.by[r.id]||0, c=R128N.by[r.id]||0;
  const imp = a>0 ? (c/a).toFixed(1)+"x" : "—";
  console.log(`  ${r.id.padEnd(13)} ${r.d.toFixed(1).padStart(5)}m ${String(a).padStart(6)} ${String(b).padStart(9)} ${String(c).padStart(12)}   ${imp.padStart(6)}`);
}
console.log(`\n总点数: 32线 ${R32.pts.length}  128线均匀 ${R128U.pts.length}  128线中心加密 ${R128N.pts.length}`);
console.log(`扫描耗时: 32线 ${R32.ms.toFixed(1)}ms   128线均匀 ${R128U.ms.toFixed(1)}ms   128线中心加密 ${R128N.ms.toFixed(1)}ms`);