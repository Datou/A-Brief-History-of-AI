import { readFileSync } from "node:fs";
import { LidarColliderSet, LidarSensor } from "../lidar-poc/lidar.js";
const snap = JSON.parse(readFileSync("out/snapshot.json", "utf8"));
const ego = snap.ego;
const H = ego.heading, COS = Math.cos(H), SIN = Math.sin(H);
const worldToEgo = (x, z) => { const dx = x - ego.x, dz = z - ego.z; return { right: dx * COS + dz * SIN, ahead: dx * SIN - dz * COS }; };
const egoToWorld = (r, a) => ({ x: ego.x + r * COS + a * SIN, z: ego.z + r * SIN - a * COS });
const BEV = { sizeM: 80, cellM: 0.4 }, N = 200, HALF = 40;
const CAM = { width: 640, height: 360, hfovDeg: 90, mountHeight: 1.8, mountAhead: 1.2 };
const W = 640, Hh = 360;
const f = W / 2 / Math.tan((CAM.hfovDeg * Math.PI) / 360);
const camX = ego.x + CAM.mountAhead * SIN, camZ = ego.z - CAM.mountAhead * COS, camY = CAM.mountHeight;

function pointSegDist(px, pz, ax, az, bx, bz) {
  const vx = bx - ax, vz = bz - az, wx = px - ax, wz = pz - az;
  const L = vx * vx + vz * vz; let t = L > 0 ? (wx * vx + wz * vz) / L : 0;
  t = t < 0 ? 0 : t > 1 ? 1 : t;
  return Math.sqrt((px - (ax + vx * t)) ** 2 + (pz - (az + vz * t)) ** 2);
}
const nodeById = Object.fromEntries(snap.nodes.map((n) => [n.id, n]));
const roadSegs = [];
for (const ed of snap.edges) { const a = nodeById[ed.a], b = nodeById[ed.b]; if (!a || !b) continue;
  if (Math.sqrt(((a.x+b.x)/2-ego.x)**2 + ((a.z+b.z)/2-ego.z)**2) > 110) continue;
  roadSegs.push({ ax: a.x, az: a.z, bx: b.x, bz: b.z, half: ed.width/2 }); }
const buildings = snap.objects.filter(o => o.type === "building").map((o,i)=>({x:o.x,z:o.z,width:o.width,depth:o.depth,height:o.height,heading:-(o.rotation||0),gid:i}));
const trees = snap.objects.filter(o => o.type === "tree").map((o,i)=>({x:o.x,z:o.z,r:1.3,height:o.height||6,gid:i}));
const actors = [...snap.traffic.map(v=>({...v,kind:"vehicle"})), ...snap.pedestrians.map(v=>({...v,kind:"pedestrian"}))];
const colliders = new LidarColliderSet();
colliders.addFootprint({ x:0,z:0,width:900,depth:900,height:0.2,base:-0.2,tag:"ground" });
for (const b of buildings) colliders.addFootprint({x:b.x,z:b.z,width:b.width,depth:b.depth,height:b.height,heading:b.heading,tag:"bld"+b.gid});
for (const t of trees) colliders.addCylinder({x:t.x,z:t.z,radius:0.9,height:t.height,tag:"tree"+t.gid});
for (const a of actors) colliders.addFootprint({x:a.x,z:a.z,width:a.kind==="pedestrian"?0.6:a.width,depth:a.kind==="pedestrian"?0.6:a.depth,height:a.kind==="pedestrian"?1.7:1.5,heading:a.heading,tag:a.id});

const hist = {};
let obstaclePixels = 0, insideGrid = 0, outsideGrid = 0, sky = 0;
const samples = [];
for (let py = 0; py < Hh; py++) {
  for (let px = 0; px < W; px++) {
    const u = px - W/2, v = py - Hh/2;
    const rr = u/f, uu = -v/f, aa = 1;
    const n = Math.sqrt(rr*rr+uu*uu+aa*aa);
    const er = rr/n, eu = uu/n, ea = aa/n;
    const dx = er*COS + ea*SIN, dz = er*SIN - ea*COS, dy = eu;
    const t = colliders.scanRay(camX, camY, camZ, dx, dy, dz, 0.3, 140);
    if (t < 0) { hist.SKY = (hist.SKY||0)+1; sky++; continue; }
    const tag = colliders._bestTag;
    const kind = tag === "ground" ? "GROUND" : tag.startsWith("bld") ? "BUILDING" : tag.startsWith("tree") ? "TREE" : tag.startsWith("vehicle") ? "VEHICLE" : tag.startsWith("pedestrian") ? "PEDESTRIAN" : "OTHER";
    hist[kind] = (hist[kind]||0)+1;
    if (kind === "GROUND" || kind === "SKY") continue;
    obstaclePixels++;
    // 用真值深度反投影
    const wx = camX + er*t*COS + ea*t*SIN, wz = camZ + er*t*SIN - ea*t*COS;
    const e = worldToEgo(wx, wz);
    const ir = Math.floor((e.right + HALF)/BEV.cellM), ia = Math.floor((HALF - e.ahead)/BEV.cellM);
    if (ir >= 0 && ia >= 0 && ir < N && ia < N) insideGrid++; else { outsideGrid++; if (samples.length < 5) samples.push({kind, right: +e.right.toFixed(1), ahead: +e.ahead.toFixed(1)}); }
  }
}
console.log("像素类别直方图:", JSON.stringify(hist));
console.log(`障碍像素 ${obstaclePixels}  -> 网格内 ${insideGrid}  网格外 ${outsideGrid}`);
console.log("网格外样本:", JSON.stringify(samples));
console.log(`\n真值深度的反投影落点分布（抽样 5 个障碍像素）:`);
let shown = 0;
for (let py = 100; py < Hh && shown < 5; py += 40) {
  for (let px = 100; px < W && shown < 5; px += 120) {
    const u = px - W/2, v = py - Hh/2;
    const rr = u/f, uu = -v/f, aa = 1, n = Math.sqrt(rr*rr+uu*uu+aa*aa);
    const er = rr/n, eu = uu/n, ea = aa/n;
    const dx = er*COS + ea*SIN, dz = er*SIN - ea*COS, dy = eu;
    const t = colliders.scanRay(camX, camY, camZ, dx, dy, dz, 0.3, 140);
    if (t < 0) continue;
    const wx = camX + er*t*COS + ea*t*SIN, wz = camZ + er*t*SIN - ea*t*COS;
    const e = worldToEgo(wx, wz);
    console.log(`  像素(${px},${py}) tag=${colliders._bestTag} 深度=${t.toFixed(1)} -> ego right=${e.right.toFixed(1)} ahead=${e.ahead.toFixed(1)}`);
    shown++;
  }
}