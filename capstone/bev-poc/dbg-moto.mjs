import { readFileSync } from "node:fs";
import { LidarColliderSet, LidarSensor } from "../lidar-poc/lidar.js";
const snap = JSON.parse(readFileSync("out/live-state.json", "utf8"));
const ego = snap.ego;
const H = ego.heading, COS = Math.cos(H), SIN = Math.sin(H);
const worldToEgo = (x, z) => { const dx=x-ego.x, dz=z-ego.z; return { right: dx*COS+dz*SIN, ahead: dx*SIN-dz*COS }; };
const hex2rgb = (h) => (h&&h[0]==="#")?[parseInt(h.slice(1,3),16),parseInt(h.slice(3,5),16),parseInt(h.slice(5,7),16)]:[150,150,150];
function insideBox(px,pz,cx,cz,w,d,hh){ const c=Math.cos(hh),s=Math.sin(hh); const dx=px-cx,dz=pz-cz;
  return Math.abs(dx*c+dz*s)<=w/2 && Math.abs(dx*s-dz*c)<=d/2; }
const nodeById = Object.fromEntries(snap.nodes.map(n=>[n.id,n]));
const roadSegs = [];
for (const ed of snap.edges) { const a=nodeById[ed.a], b=nodeById[ed.b]; if(!a||!b) continue;
  roadSegs.push({ax:a.x,az:a.z,bx:b.x,bz:b.z,half:ed.width/2}); }
const buildings = snap.objects.filter(o=>o.type==="building");
const trees = snap.objects.filter(o=>o.type==="tree");
const actors = [...snap.traffic.map(v=>({...v,kind:"vehicle",color:hex2rgb(v.color)})), ...snap.pedestrians.map(v=>({...v,kind:"pedestrian",color:[190,110,210]}))];
const colliders = new LidarColliderSet();
colliders.addFootprint({x:0,z:0,width:900,depth:900,height:0.2,base:-0.2,tag:"ground"});
buildings.forEach((b,i)=>colliders.addFootprint({x:b.x,z:b.z,width:b.width,depth:b.depth,height:b.height,heading:-(b.rotation||0),tag:"bld"+i}));
trees.forEach((t,i)=>colliders.addCylinder({x:t.x,z:t.z,radius:0.9,height:t.height||6,tag:"tree"+i}));
for (const a of actors) colliders.addFootprint({x:a.x,z:a.z,width:a.kind==="pedestrian"?0.6:a.width,depth:a.kind==="pedestrian"?0.6:a.depth,height:a.kind==="pedestrian"?1.7:1.5,heading:a.heading,tag:a.id});
const lidar = new LidarSensor({channels:32,azimuthSamples:2048,range:80,mountHeight:1.75,mountAhead:1.2,verticalFovDeg:[-30,10]});
const scan = lidar.scan({x:ego.x,z:ego.z,heading:H}, colliders);
console.log(`点云 ${scan.points.length} 点`);
console.log("\n车辆清单（ego 帧）:");
for (const v of snap.traffic) {
  const e = worldToEgo(v.x, v.z), d = Math.hypot(e.right, e.ahead);
  // 在车体包围盒（放大 1.5 倍）内的回波数
  let inBox = 0, maxUp = -99;
  for (const p of scan.points) {
    const w2 = worldToEgo(0,0);   // 占位
    if (false) {}
  }
  // 用点云的 ego 坐标直接判
  for (const p of scan.points) {
    const dx = p.right - e.right, da = p.ahead - e.ahead;
    if (Math.abs(dx) <= v.width*0.8 && Math.abs(da) <= v.depth*0.8) { inBox++; if (p.up > maxUp) maxUp = p.up; }
  }
  console.log(`  ${v.id.padEnd(12)} ${String(v.type).padEnd(11)} ahead ${e.ahead.toFixed(1).padStart(6)} right ${e.right.toFixed(1).padStart(6)}  dist ${d.toFixed(1).padStart(5)}m  尺寸 ${v.width}x${v.depth}  包围盒内回波 ${inBox}  最高 ${maxUp>-99?maxUp.toFixed(2):"-"}m`);
}
console.log("\n被 LiDAR 命中的 tag 统计（前 10）:");
const hist = {};
for (const p of scan.points) hist[p.tag] = (hist[p.tag]||0)+1;
Object.entries(hist).sort((a,b)=>b[1]-a[1]).slice(0,10).forEach(([k,n])=>console.log(`  ${k}: ${n}`));