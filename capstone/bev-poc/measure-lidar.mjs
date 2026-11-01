import { readFileSync } from "node:fs";
import { LidarColliderSet, LidarSensor } from "../lidar-poc/lidar.js";
const snap = JSON.parse(readFileSync("out/live-state.json", "utf8"));
const ego = snap.ego, H = ego.heading, COS = Math.cos(H), SIN = Math.sin(H);
const w2e = (x,z) => { const dx=x-ego.x, dz=z-ego.z; return { right: dx*COS+dz*SIN, ahead: dx*SIN-dz*COS }; };
const blds = snap.objects.filter(o=>o.type==="building"), trs = snap.objects.filter(o=>o.type==="tree");
const actors = [...snap.traffic.map(v=>({...v,kind:"vehicle"})), ...snap.pedestrians.map(v=>({...v,kind:"pedestrian"}))];
const col = new LidarColliderSet();
col.addFootprint({x:0,z:0,width:1500,depth:1500,height:0.2,base:-0.2,tag:"ground"});
blds.forEach((b,i)=>col.addFootprint({x:b.x,z:b.z,width:b.width,depth:b.depth,height:b.height,heading:-(b.rotation||0),tag:"bld"+i}));
trs.forEach((t,i)=>col.addCylinder({x:t.x,z:t.z,radius:0.9,height:t.height||6,tag:"tree"+i}));
for (const a of actors) col.addFootprint({x:a.x,z:a.z,width:a.kind==="pedestrian"?0.6:a.width,depth:a.kind==="pedestrian"?0.6:a.depth,height:a.kind==="pedestrian"?1.7:1.5,heading:a.heading,tag:a.id});

const CFG = { channels:32, azimuthSamples:2048, range:80, mountHeight:1.75, mountAhead:1.2, verticalFovDeg:[-30,10] };
const lidar = new LidarSensor(CFG);
const scan = lidar.scan({x:ego.x,z:ego.z,heading:H}, col);
console.log(`配置: ${CFG.channels} 线 x ${CFG.azimuthSamples} 方位 = ${scan.rays} 射线, 共 ${scan.points.length} 点`);
const vSpanDeg = CFG.verticalFovDeg[1] - CFG.verticalFovDeg[0];
const vStep = vSpanDeg / (CFG.channels - 1), hStep = 360 / CFG.azimuthSamples;
console.log(`垂直角分辨率 ${vStep.toFixed(2)}°   水平 ${hStep.toFixed(3)}°   各向异性 ${(vStep/hStep).toFixed(1)}:1`);
console.log("\n理论：标准轿车(1.9x4.6x1.5m)与行人(0.6x1.7m)在不同距离的回波数");
console.log("  距离   垂直点间距   车:命中线数  车:点数   人:命中线数  人:点数");
for (const d of [5,10,20,30,50,80]) {
  const vSpace = d * Math.tan(vStep * Math.PI/180);
  const carCh = (Math.atan(1.5/d)/(vStep*Math.PI/180)), carH = (1.9/d)/(hStep*Math.PI/180);
  const pedCh = (Math.atan(1.7/d)/(vStep*Math.PI/180)), pedH = (0.6/d)/(hStep*Math.PI/180);
  console.log(`  ${String(d).padStart(3)}m   ${(vSpace*100).toFixed(0).padStart(5)}cm      ${carCh.toFixed(1).padStart(6)}     ${(carCh*carH).toFixed(0).padStart(5)}      ${pedCh.toFixed(1).padStart(6)}     ${(pedCh*pedH).toFixed(0).padStart(5)}`);
}
console.log("\n实测：本帧每个物体的真实回波数（点自带 tag，精确归属）");
console.log("  物体          距离    实际点数   等效命中线数");
const byTag = {};
for (const p of scan.points) byTag[p.tag] = (byTag[p.tag]||0)+1;
for (const v of snap.traffic) {
  const e = w2e(v.x, v.z), d = Math.hypot(e.right, e.ahead);
  const n = byTag[v.id] || 0;
  const ch = (Math.atan(1.5/d)/(vStep*Math.PI/180));
  console.log(`  ${v.id.padEnd(12)} ${d.toFixed(1).padStart(5)}m  ${String(n).padStart(6)}   ${ch.toFixed(1)} 线`);
}
for (const v of snap.pedestrians) {
  const e = w2e(v.x, v.z), d = Math.hypot(e.right, e.ahead);
  console.log(`  ${v.id.padEnd(12)} ${d.toFixed(1).padStart(5)}m  ${String(byTag[v.id]||0).padStart(6)}   ${(Math.atan(1.7/d)/(vStep*Math.PI/180)).toFixed(1)} 线（按行人高度）`);
}