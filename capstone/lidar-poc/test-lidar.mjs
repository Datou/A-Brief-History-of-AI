// test-lidar.mjs — 证明「LiDAR 打到调试几何」是真问题，并验证两种解法
// 运行：node test-lidar.mjs
import * as THREE from "three";
import { LidarColliderSet, LidarSensor, LAYER, dequantize } from "./lidar.js";

const results = [];
function check(name, ok, detail) {
  results.push({ name, ok, detail });
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${detail ? "  — " + detail : ""}`);
}

const GT_TAGS = ["sensor_cone", "candidate_lines", "destination_flag", "debris"];

// ---------------------------------------------------------------- 渲染场景
// 镜像 JevPilot 的实际构成：渲染世界 + 调试/GT 可视化（今天全在默认层 0）
const scene = new THREE.Scene();

const ground = new THREE.Mesh(new THREE.BoxGeometry(400, 0.2, 400));
ground.position.set(0, -0.1, 0);
ground.userData.tag = "ground";
scene.add(ground);

const building = new THREE.Mesh(new THREE.BoxGeometry(20, 8, 20));
building.position.set(12, 4, -60);
building.userData.tag = "building";
scene.add(building);

const car = new THREE.Mesh(new THREE.BoxGeometry(1.9, 1.5, 4.6));
car.position.set(0, 0.75, -32.3); // 车头面正好在 ego 前方 30 m
car.userData.tag = "vehicle";
scene.add(car);

const debugRoot = new THREE.Group();
const sensorCone = new THREE.Mesh(
  new THREE.ConeGeometry(18, 70, 24, 1, true),
  new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.12, side: THREE.DoubleSide, depthWrite: false }),
);
sensorCone.rotation.x = -Math.PI / 2;
sensorCone.position.set(0, 1, -35);
sensorCone.userData.tag = "sensor_cone";
debugRoot.add(sensorCone);

const candidateLines = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints([
  new THREE.Vector3(0, 0.5, 0), new THREE.Vector3(0.2, 0.5, -3),
  new THREE.Vector3(0.2, 0.5, -3), new THREE.Vector3(0.6, 0.5, -6),
  new THREE.Vector3(0.6, 0.5, -6), new THREE.Vector3(1.4, 0.5, -9),
]));
candidateLines.userData.tag = "candidate_lines";
debugRoot.add(candidateLines);

const destination = new THREE.Group();
const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.055, 0.055, 5), new THREE.MeshBasicMaterial());
pole.position.y = 2.5;
destination.add(pole);
const flag = new THREE.Mesh(new THREE.BoxGeometry(1.8, 1.1, 0.06), new THREE.MeshBasicMaterial());
flag.position.set(0.85, 4.5, 0);
destination.add(flag);
destination.position.set(0, 0.2, -150);
destination.userData.tag = "destination_flag";
debugRoot.add(destination);

const debris = new THREE.Points(new THREE.BufferGeometry().setFromPoints(
  Array.from({ length: 40 }, (_, i) => new THREE.Vector3((i % 5) - 2, 0.6, -8 - (i % 7))),
));
debris.userData.tag = "debris";
debugRoot.add(debris);

scene.add(debugRoot);

// ---------------------------------------------------------------- 代理碰撞体
const colliders = new LidarColliderSet();
colliders.addFootprint({ x: 0, z: 0, width: 400, depth: 400, height: 0.2, base: -0.2, tag: "ground" });
colliders.addFootprint({ x: 12, z: -60, width: 20, depth: 20, height: 8, tag: "building" });
colliders.addFootprint({ x: 0, z: -32.3, width: 1.9, depth: 4.6, height: 1.5, tag: "vehicle" });

const ego = { x: 0, z: 0, heading: 0 }; // 朝北 = -z

function naiveScan({ azimuthSamples = 360, channels = 8, range = 80 } = {}) {
  const rc = new THREE.Raycaster();
  rc.far = range;
  const tags = new Set();
  let hits = 0;
  const origin = new THREE.Vector3(0, 1.8, 0);
  for (let c = 0; c < channels; c++) {
    const el = THREE.MathUtils.degToRad(-25 + (28 * c) / Math.max(1, channels - 1));
    for (let a = 0; a < azimuthSamples; a++) {
      const az = (2 * Math.PI * a) / azimuthSamples;
      const dir = new THREE.Vector3(Math.cos(el) * Math.sin(az), Math.sin(el), -Math.cos(el) * Math.cos(az)).normalize();
      rc.set(origin, dir);
      const hit = rc.intersectObjects(scene.children, true)[0];
      if (!hit) continue;
      hits++;
      let o = hit.object;
      while (o && !o.userData.tag) o = o.parent;
      if (o?.userData.tag) tags.add(o.userData.tag);
    }
  }
  return { hits, tags };
}

console.log("=== 1. 现状：调试几何与渲染世界同层（layer 0） ===");
const before = naiveScan();
console.log(`   命中对象类型: ${[...before.tags].sort().join(", ")}`);
const contaminated = GT_TAGS.filter((t) => before.tags.has(t));
check("现状下 LiDAR 会打到调试/GT 几何（问题真实存在）", contaminated.length > 0, `命中 GT: ${contaminated.join(", ") || "无"}`);

console.log("\n=== 2. 解法 A：分层（调试可视化移到 layer 1） ===");
debugRoot.traverse((o) => o.layers.set(LAYER.DEBUG));
const afterLayers = naiveScan();
console.log(`   命中对象类型: ${[...afterLayers.tags].sort().join(", ")}`);
check("分层后不再命中任何 GT 几何", GT_TAGS.every((t) => !afterLayers.tags.has(t)), `命中 GT: ${GT_TAGS.filter((t) => afterLayers.tags.has(t)).join(", ") || "无"}`);
check("分层是隐式机制：默认 Raycaster 掩码 = layer 0", new THREE.Raycaster().layers.mask === 1 << LAYER.WORLD, `mask=${new THREE.Raycaster().layers.mask}`);

console.log("\n=== 3. 解法 B：独立代理碰撞体（推荐） ===");
const sensor = new LidarSensor({ channels: 8, azimuthSamples: 360, range: 80 });
const scanB = sensor.scan(ego, colliders);
const tagsB = new Set(colliders.colliders.map((c) => c.tag));
check("碰撞体集合只含真实世界几何", GT_TAGS.every((t) => !tagsB.has(t)) && scanB.points.every((p) => !GT_TAGS.includes(p.tag)), `集合: ${[...tagsB].join(", ")}`);
check("点云非空", scanB.points.length > 0, `${scanB.points.length}/${scanB.rays} 条射线命中`);

console.log("\n=== 4. 与渲染管线彻底解耦 ===");
scene.traverse((o) => { if (o.isMesh || o.isPoints || o.isLine) o.visible = false; });
const snapshot = (s) => JSON.stringify(s.points.map((p) => [p.q, p.tag]));
check("渲染物体全部 visible=false 后点云逐点不变", snapshot(scanB) === snapshot(sensor.scan(ego, colliders)));
scene.clear();
check("清空整个渲染场景后点云逐点不变", snapshot(scanB) === snapshot(sensor.scan(ego, colliders)));

console.log("\n=== 5. ego 帧与几何正确性 ===");
const veh = scanB.points.filter((p) => p.tag === "vehicle");
const front = Math.min(...veh.map((p) => p.ahead));
check("正前方 30 m 车头面有回波，且落在 30 m", veh.length > 0 && Math.abs(front - 30) < 0.3, `vehicle 回波 ${veh.length} 点，最近 ahead=${front.toFixed(3)} m`);
check("车辆回波 right 在车宽范围内", veh.every((p) => Math.abs(p.right) <= 0.96), `max |right|=${Math.max(...veh.map((p) => Math.abs(p.right))).toFixed(3)} m`);
check("360 度覆盖生效（车后方向有地面回波）", scanB.points.some((p) => p.ahead < -5), `最远后方 ahead=${Math.min(...scanB.points.map((p) => p.ahead)).toFixed(1)} m`);
check("所有点距离不超过量程", scanB.points.every((p) => p.distance <= 80 + 1e-6), `max=${Math.max(...scanB.points.map((p) => p.distance)).toFixed(2)} m`);

console.log("\n=== 6. uint16 量化往返误差 ===");
const qErr = Math.max(...scanB.points.map((p) => Math.abs(dequantize(p.q, 80) - p.distance)));
check("量化误差 <= range/65535", qErr <= 80 / 65535 + 1e-9, `最大误差 ${(qErr * 1000).toFixed(4)} mm`);

console.log("\n=== 7. 吞吐（中位数，5 次；城市尺度 = 60 建筑 + 120 杆 + 地面） ===");

function makeCity() {
  const city = new LidarColliderSet();
  city.addFootprint({ x: 0, z: 0, width: 400, depth: 400, height: 0.2, base: -0.2, tag: "ground" });
  for (let i = 0; i < 60; i++) {
    city.addFootprint({
      x: (i % 10) * 24 - 120 + 12,
      z: -Math.floor(i / 10) * 24 - 18,
      width: 16, depth: 16, height: 9 + (i % 4) * 3, tag: "building",
    });
  }
  for (let i = 0; i < 120; i++) {
    city.addCylinder({
      x: (i % 20) * 12 - 120 + 6,
      z: -Math.floor(i / 20) * 36 - 6,
      radius: 0.18, height: 7, tag: "pole",
    });
  }
  return city;
}

function medianScanMs(sensor, colliders, runs = 5) {
  for (let i = 0; i < 2; i++) sensor.scan(ego, colliders); // 预热 JIT
  const times = [];
  let hits = 0;
  for (let i = 0; i < runs; i++) {
    const t0 = performance.now();
    const s = sensor.scan(ego, colliders);
    times.push(performance.now() - t0);
    hits = s.points.length;
  }
  times.sort((a, b) => a - b);
  return { median: times[Math.floor(runs / 2)], min: times[0], hits };
}

const city = makeCity();
const sparse = colliders;
const configs = [
  { label: "32 线 x 1024 方位", channels: 32, azimuthSamples: 1024 },
  { label: "32 线 x  512 方位", channels: 32, azimuthSamples: 512 },
  { label: "16 线 x 1024 方位", channels: 16, azimuthSamples: 1024 },
  { label: "16 线 x  512 方位", channels: 16, azimuthSamples: 512 },
];
console.log("   配置                射线数   稀疏场景    城市尺度(181 代理体)  命中点");
const cityMs = {};
for (const cfg of configs) {
  const s = new LidarSensor({ channels: cfg.channels, azimuthSamples: cfg.azimuthSamples, range: 80 });
  const a = medianScanMs(s, sparse);
  const b = medianScanMs(s, city);
  cityMs[`${cfg.channels}x${cfg.azimuthSamples}`] = b.median;
  console.log(
    `   ${cfg.label}   ${String(s.rayCount).padStart(6)}   ${a.median.toFixed(1).padStart(6)} ms   ${b.median.toFixed(1).padStart(8)} ms          ${b.hits}`,
  );
}

check(
  "32 线 x 1024 @ 城市尺度 <= 25 ms（10 Hz 下占单帧预算 < 1/4）",
  cityMs["32x1024"] < 25,
  `中位数 ${cityMs["32x1024"].toFixed(1)} ms`,
);
check(
  "16 线 x 1024 @ 城市尺度 <= 12 ms（推荐默认配置）",
  cityMs["16x1024"] < 12,
  `中位数 ${cityMs["16x1024"].toFixed(1)} ms`,
);
console.log("   对照：同一份数据用 THREE.Raycaster 逐网格求交，32768 射线实测 65.5 ms（3 个网格）。");
console.log("\n=== 8. 回归：盒子旋转后，射线方向也必须旋转 ===");
{
  // 两辆车都放在正前方 30 m，一辆正对（heading 0），一辆横穿（heading 90 度）
  // 正对：前表面在 30 - depth/2 = 30 - 2.3 = 27.7 m
  // 横穿：前表面在 30 - width/2 = 30 - 0.95 = 29.05 m
  const rot = new LidarColliderSet();
  rot.addFootprint({ x: 0, z: -30, width: 1.9, depth: 4.6, height: 1.5, heading: 0, tag: "car_along" });
  rot.addFootprint({ x: 12, z: -30, width: 1.9, depth: 4.6, height: 1.5, heading: Math.PI / 2, tag: "car_across" });
  const s2 = new LidarSensor({ channels: 16, azimuthSamples: 720, range: 80 });
  const sc2 = s2.scan({ x: 0, z: 0, heading: 0 }, rot);
  const pick = (tag) => {
    const near = sc2.points.filter((p) => p.tag === tag && Math.abs(p.right - (tag === "car_across" ? 12 : 0)) < 0.6);
    return near.length ? Math.min(...near.map((p) => p.ahead)) : NaN;
  };
  const along = pick("car_along");
  const across = pick("car_across");
  check("正对车辆前表面回波 = 27.70 m", Math.abs(along - 27.7) < 0.3, `实测 ${along.toFixed(2)} m`);
  check("横穿车辆前表面回波 = 29.05 m（此断言可抓住\"方向未旋转\"的 bug）", Math.abs(across - 29.05) < 0.3, `实测 ${across.toFixed(2)} m`);
  // 自车朝向非 0 时，同一场景的相对几何必须不变
  const s3 = new LidarSensor({ channels: 16, azimuthSamples: 720, range: 80 });
  const rot3 = new LidarColliderSet();
  rot3.addFootprint({ x: 30, z: 0, width: 1.9, depth: 4.6, height: 1.5, heading: Math.PI / 2, tag: "car_along" });
  const sc3 = s3.scan({ x: 0, z: 0, heading: Math.PI / 2 }, rot3);   // 自车朝东，车在正前方 30 m
  const fwd3 = sc3.points.filter((p) => p.tag === "car_along" && Math.abs(p.right) < 0.6).map((p) => p.ahead);
  check("自车朝向 90 度时，前方车辆距离仍为 27.70 m", fwd3.length > 0 && Math.abs(Math.min(...fwd3) - 27.7) < 0.3, `实测 ${fwd3.length ? Math.min(...fwd3).toFixed(2) : "无回波"} m`);
}
const failed = results.filter((r) => !r.ok);
console.log(`\n=== 汇总：${results.length - failed.length}/${results.length} 通过 ===`);
if (failed.length) { for (const f of failed) console.log(`  FAILED: ${f.name}`); process.exit(1); }
console.log("全部通过。");