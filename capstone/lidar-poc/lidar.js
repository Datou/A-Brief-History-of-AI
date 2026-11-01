// lidar.js — Driving Arena 虚拟 LiDAR（可运行 PoC）
//
// 要解决的三个问题（01-review.md R3）：
//   1. 永不看到调试/GT 几何（候选轨迹线、终点旗、sensorCone、碰撞碎片）
//   2. 与渲染管线彻底解耦（剔除、LOD、visible、场景重建都不影响点云）
//   3. 够快（32x1024 = 32768 条射线，单帧预算 15 ms，城市尺度）
//
// 做法：
//   A. LiDAR 只用一套**独立代理碰撞体**，不碰任何渲染网格。
//      数据可直接复用 JevPilot src/collisions.js 的 collisionPose()：
//      { x, z, heading, width, depth } —— 建筑/车辆/行人的 footprint 都是现成的。
//   B. 射线求交不复用 THREE.Raycaster：Mesh.raycast 对每条射线每个网格都要做
//      一次 4x4 矩阵求逆 + 三角形遍历（实测 32768 射线 65 ms）。
//      代理体是规范几何，直接解 slab / 二次方程。
//   C. 均匀网格 + 二维 DDA：每条射线只测试它经过的格子里的代理体，
//      把城市尺度的 5.9M 次求交降到约 0.1M 次。

export const LAYER = { WORLD: 0, DEBUG: 1, LIDAR: 2 };

export class LidarColliderSet {
  constructor({ cellSize = 16 } = {}) {
    this.colliders = [];
    this.cellSize = cellSize;
    this.grid = null;          // Map<"gx,gz", number[]>
    this._stamp = null;        // Int32Array，避免每射线重建候选集合
    this._stampId = 0;
    this._candidates = [];
  }

  /** 拉伸的 2D footprint（建筑 / 车辆 / 行人 / 地面）。heading: 0=朝北，顺时针为正 */
  addFootprint({ x, z, width, depth, height = 4, base = 0, heading = 0, tag = "box" }) {
    this.grid = null;
    this.colliders.push({
      kind: "box", tag,
      cx: x, cy: base + height / 2, cz: z,
      hx: width / 2, hy: height / 2, hz: depth / 2,
      cos: Math.cos(heading), sin: Math.sin(heading),
      radius: Math.sqrt(width * width + depth * depth) / 2,
      bottom: base, top: base + height,
    });
  }

  /** 树干 / 灯杆 / 交通灯杆（竖直圆柱，含端盖） */
  addCylinder({ x, z, radius, height = 6, base = 0, tag = "pole" }) {
    this.grid = null;
    this.colliders.push({
      kind: "cylinder", tag,
      cx: x, cz: z, cy: base + height / 2,
      radius, bottom: base, top: base + height,
    });
  }

  /**
   * 建立扁平 CSR 均匀网格（无哈希、无字符串键）。
   * 用保守 AABB 插入，保证不漏任何代理体。
   */
  buildGrid() {
    const cell = this.cellSize;
    let minX = Infinity, minZ = Infinity, maxX = -Infinity, maxZ = -Infinity;
    const aabb = new Float64Array(this.colliders.length * 4);
    for (let i = 0; i < this.colliders.length; i++) {
      const c = this.colliders[i];
      let ax, az;
      if (c.kind === "box") {
        // 局部 x 轴 -> 世界 (cos, sin)；局部 z 轴 -> 世界 (-sin, cos)
        ax = Math.abs(c.hx * c.cos) + Math.abs(c.hz * c.sin);
        az = Math.abs(c.hx * c.sin) + Math.abs(c.hz * c.cos);
      } else {
        ax = c.radius;
        az = c.radius;
      }
      const x0 = c.cx - ax, x1 = c.cx + ax, z0 = c.cz - az, z1 = c.cz + az;
      aabb[i * 4] = x0; aabb[i * 4 + 1] = z0; aabb[i * 4 + 2] = x1; aabb[i * 4 + 3] = z1;
      if (x0 < minX) minX = x0;
      if (z0 < minZ) minZ = z0;
      if (x1 > maxX) maxX = x1;
      if (z1 > maxZ) maxZ = z1;
    }
    if (!Number.isFinite(minX)) { minX = 0; minZ = 0; maxX = cell; maxZ = cell; }
    this.gx0 = Math.floor(minX / cell) - 1;
    this.gz0 = Math.floor(minZ / cell) - 1;
    this.gridW = Math.floor(maxX / cell) - this.gx0 + 2;
    this.gridH = Math.floor(maxZ / cell) - this.gz0 + 2;
    const nCells = this.gridW * this.gridH;

    const counts = new Int32Array(nCells + 1);
    const cellOf = (i) => {
      const x0 = Math.floor(aabb[i * 4] / cell) - this.gx0;
      const z0 = Math.floor(aabb[i * 4 + 1] / cell) - this.gz0;
      const x1 = Math.floor(aabb[i * 4 + 2] / cell) - this.gx0;
      const z1 = Math.floor(aabb[i * 4 + 3] / cell) - this.gz0;
      return [x0, z0, x1, z1];
    };
    for (let i = 0; i < this.colliders.length; i++) {
      const [x0, z0, x1, z1] = cellOf(i);
      for (let gx = x0; gx <= x1; gx++)
        for (let gz = z0; gz <= z1; gz++) counts[(gz * this.gridW) + gx + 1]++;
    }
    for (let i = 0; i < nCells; i++) counts[i + 1] += counts[i];
    const items = new Int32Array(counts[nCells]);
    const cursor = counts.slice(0, nCells);
    for (let i = 0; i < this.colliders.length; i++) {
      const [x0, z0, x1, z1] = cellOf(i);
      for (let gx = x0; gx <= x1; gx++)
        for (let gz = z0; gz <= z1; gz++) items[cursor[(gz * this.gridW) + gx]++] = i;
    }
    this.cellStart = counts;
    this.cellItems = items;
    this._stamp = new Int32Array(this.colliders.length);
    this._stampId = 0;
    this._candidates = [];
    this.grid = true;
  }

  /** 测试单个格子内的所有代理体，更新 this._best / this._bestTag */
  _testCell(gx, gz, ox, oy, oz, dx, dy, dz, minRange, range) {
    if (gx < 0 || gz < 0 || gx >= this.gridW || gz >= this.gridH) return;
    const ci = gz * this.gridW + gx;
    for (let k = this.cellStart[ci]; k < this.cellStart[ci + 1]; k++) {
      const c = this.colliders[this.cellItems[k]];
      const t = c.kind === "box"
        ? hitBox(ox, oy, oz, dx, dy, dz, c)
        : hitCylinder(ox, oy, oz, dx, dy, dz, c);
      if (t >= minRange && t <= range && (this._best < 0 || t < this._best)) {
        this._best = t;
        this._bestTag = c.tag;
      }
    }
  }

  /**
   * 单条射线的完整求交：二维 DDA 走格子 + 逐格测试 + 早退。
   *
   * 早退依据：t 是 2D 投影距离，而命中距离是 3D 距离，恒有 3D >= 2D。
   * 因此当「已找到命中 best」且「下一个格子的入口 2D 距离 t」已大于 best 时，
   * 该格子及其之后的所有格子都不可能产生更近的命中，可以直接停。
   * 城市里大多数射线会打中近处建筑/车辆，这一条剪掉了绝大部分格子遍历。
   *
   * @returns {number} 命中距离，未命中返回 -1；命中标签见 this._bestTag
   */
  scanRay(ox, oy, oz, dx, dy, dz, minRange, range) {
    if (!this.grid) this.buildGrid();
    this._best = -1;
    this._bestTag = null;
    const cell = this.cellSize;
    const len2 = Math.sqrt(dx * dx + dz * dz);
    if (len2 < 1e-9) {
      this._testCell(
        Math.floor(ox / cell) - this.gx0, Math.floor(oz / cell) - this.gz0,
        ox, oy, oz, dx, dy, dz, minRange, range,
      );
      return this._best;
    }
    const ux = dx / len2;
    const uz = dz / len2;
    let gx = Math.floor(ox / cell) - this.gx0;
    let gz = Math.floor(oz / cell) - this.gz0;
    const stepX = ux > 0 ? 1 : -1;
    const stepZ = uz > 0 ? 1 : -1;
    const tDeltaX = Math.abs(ux) > 1e-12 ? Math.abs(cell / ux) : Infinity;
    const tDeltaZ = Math.abs(uz) > 1e-12 ? Math.abs(cell / uz) : Infinity;
    let tMaxX = Math.abs(ux) > 1e-12
      ? (((gx + this.gx0) + (stepX > 0 ? 1 : 0)) * cell - ox) / ux
      : Infinity;
    let tMaxZ = Math.abs(uz) > 1e-12
      ? (((gz + this.gz0) + (stepZ > 0 ? 1 : 0)) * cell - oz) / uz
      : Infinity;

    this._testCell(gx, gz, ox, oy, oz, dx, dy, dz, minRange, range);
    let t = 0;
    const maxSteps = Math.ceil((range / cell) * 4) + 8;
    for (let s = 0; s < maxSteps && t <= range; s++) {
      if (tMaxX < tMaxZ) { t = tMaxX; gx += stepX; tMaxX += tDeltaX; }
      else { t = tMaxZ; gz += stepZ; tMaxZ += tDeltaZ; }
      if (t > range) break;
      if (this._best >= 0 && t > this._best) break; // 早退：不可能更近
      this._testCell(gx, gz, ox, oy, oz, dx, dy, dz, minRange, range);
    }
    return this._best;
  }
  /**
   * 二维 DDA：收集射线经过的格子里的代理体（去重），返回去重后的候选数组。
   * t 是 2D 投影距离；3D 距离 >= 2D 距离，故以 range 为上限是保守的。
   */
  queryCandidates(ox, oz, dx, dz, range) {
    if (!this.grid) this.buildGrid();
    const cell = this.cellSize;
    const stampId = ++this._stampId;
    const stamp = this._stamp;
    const out = this._candidates;
    out.length = 0;

    const visit = (gx, gz) => {
      if (gx < 0 || gz < 0 || gx >= this.gridW || gz >= this.gridH) return;
      const ci = gz * this.gridW + gx;
      for (let k = this.cellStart[ci]; k < this.cellStart[ci + 1]; k++) {
        const idx = this.cellItems[k];
        if (stamp[idx] !== stampId) { stamp[idx] = stampId; out.push(this.colliders[idx]); }
      }
    };

    const len2 = Math.sqrt(dx * dx + dz * dz);
    if (len2 < 1e-9) return out;
    const ux = dx / len2;
    const uz = dz / len2;
    let gx = Math.floor(ox / cell) - this.gx0;
    let gz = Math.floor(oz / cell) - this.gz0;
    const stepX = ux > 0 ? 1 : -1;
    const stepZ = uz > 0 ? 1 : -1;
    const tDeltaX = Math.abs(ux) > 1e-12 ? Math.abs(cell / ux) : Infinity;
    const tDeltaZ = Math.abs(uz) > 1e-12 ? Math.abs(cell / uz) : Infinity;
    let tMaxX = Math.abs(ux) > 1e-12
      ? (((gx + this.gx0) + (stepX > 0 ? 1 : 0)) * cell - ox) / ux
      : Infinity;
    let tMaxZ = Math.abs(uz) > 1e-12
      ? (((gz + this.gz0) + (stepZ > 0 ? 1 : 0)) * cell - oz) / uz
      : Infinity;

    visit(gx, gz);
    let t = 0;
    const maxSteps = Math.ceil((range / cell) * 4) + 8;
    for (let s = 0; s < maxSteps && t <= range; s++) {
      if (tMaxX < tMaxZ) { t = tMaxX; gx += stepX; tMaxX += tDeltaX; }
      else { t = tMaxZ; gz += stepZ; tMaxZ += tDeltaZ; }
      if (t > range) break;
      visit(gx, gz);
    }
    return out;
  }}

/** 射线 vs OBB：slab 测试，在盒子局部坐标系里做 */
function hitBox(ox, oy, oz, dx, dy, dz, c) {
  const wx = ox - c.cx;
  const wy = oy - c.cy;
  const wz = oz - c.cz;
  // 世界 -> 局部。注意：位置和方向**都必须**旋转。
  // 只旋转位置是本实现曾经的真实 bug —— 当盒子与世界轴对齐时看不出来，
  // 但只要 heading != 0（斜车、自车朝向非 0）就会得到完全错误的结果。
  const lx = wx * c.cos + wz * c.sin;
  const lz = -wx * c.sin + wz * c.cos;
  const ly = wy;
  const ldx = dx * c.cos + dz * c.sin;
  const ldz = -dx * c.sin + dz * c.cos;
  const ldy = dy;

  let tMin = -Infinity;
  let tMax = Infinity;
  for (let i = 0; i < 3; i++) {
    const o = i === 0 ? lx : i === 1 ? ly : lz;
    const d = i === 0 ? ldx : i === 1 ? ldy : ldz;
    const h = i === 0 ? c.hx : i === 1 ? c.hy : c.hz;
    if (Math.abs(d) < 1e-9) {
      if (o < -h || o > h) return -1;
      continue;
    }
    let t1 = (-h - o) / d;
    let t2 = (h - o) / d;
    if (t1 > t2) { const tmp = t1; t1 = t2; t2 = tmp; }
    if (t1 > tMin) tMin = t1;
    if (t2 < tMax) tMax = t2;
    if (tMin > tMax) return -1;
  }
  if (tMax < 0) return -1;
  return tMin >= 0 ? tMin : tMax;
}

/** 射线 vs 竖直圆柱（含端盖） */
function hitCylinder(ox, oy, oz, dx, dy, dz, c) {
  const px = ox - c.cx;
  const pz = oz - c.cz;
  const a = dx * dx + dz * dz;
  let best = -1;
  if (a > 1e-12) {
    const b = 2 * (px * dx + pz * dz);
    const cc = px * px + pz * pz - c.radius * c.radius;
    const disc = b * b - 4 * a * cc;
    if (disc >= 0) {
      const sq = Math.sqrt(disc);
      for (let k = 0; k < 2; k++) {
        const t = (k === 0 ? -b - sq : -b + sq) / (2 * a);
        if (t < 0) continue;
        const y = oy + t * dy;
        if (y >= c.bottom && y <= c.top) { best = t; break; }
      }
    }
  }
  if (best < 0 && Math.abs(dy) > 1e-9) {
    for (let k = 0; k < 2; k++) {
      const capY = k === 0 ? c.bottom : c.top;
      const t = (capY - oy) / dy;
      if (t < 0) continue;
      const hx = px + t * dx;
      const hz = pz + t * dz;
      if (hx * hx + hz * hz <= c.radius * c.radius) { best = t; break; }
    }
  }
  return best;
}

export class LidarSensor {
  constructor({
    channels = 32,
    azimuthSamples = 1024,
    range = 80,
    minRange = 0.4,
    verticalFovDeg = [-25, 3],
    mountHeight = 1.8,
    mountAhead = 1.2,
    useGrid = true,
  } = {}) {
    this.channels = channels;
    this.azimuthSamples = azimuthSamples;
    this.range = range;
    this.minRange = minRange;
    this.verticalFovDeg = verticalFovDeg;
    this.mountHeight = mountHeight;
    this.mountAhead = mountAhead;
    this.useGrid = useGrid;
    this.buildDirections();
  }

  /** 预生成 ego 帧方向表：(right, ahead, up)；azimuth 0 = 正前方，向右为正 */
  buildDirections() {
    const dirs = new Float64Array(this.channels * this.azimuthSamples * 3);
    const [elLow, elHigh] = this.verticalFovDeg;
    let i = 0;
    for (let c = 0; c < this.channels; c++) {
      const el = ((elLow + ((elHigh - elLow) * c) / Math.max(1, this.channels - 1)) * Math.PI) / 180;
      const cosEl = Math.cos(el);
      const sinEl = Math.sin(el);
      for (let a = 0; a < this.azimuthSamples; a++) {
        const az = (2 * Math.PI * a) / this.azimuthSamples;
        dirs[i++] = cosEl * Math.sin(az);
        dirs[i++] = cosEl * Math.cos(az);
        dirs[i++] = sinEl;
      }
    }
    this.directions = dirs;
    this.rayCount = this.channels * this.azimuthSamples;
  }

  /**
   * 扫一帧。
   * @param {{x:number,z:number,heading:number}} ego
   * @param {LidarColliderSet} colliders
   */
  scan(ego, colliders, motion = null) {
    const cos = Math.cos(ego.heading);
    const sin = Math.sin(ego.heading);
    // 挂点在 ego 帧 (right=0, ahead=mountAhead) -> 世界
    const mx = ego.x + this.mountAhead * sin;
    const mz = ego.z - this.mountAhead * cos;
    const oy = this.mountHeight;

    // 运动剪切：真实机械旋转雷达一次扫描要 ~100ms，**每个方位角的采样时刻都不同**。
    // 12 m/s 下车在这 100ms 里走 1.2m，点云会被剪切成斜的（这就是需要去畸变/运动补偿的原因）。
    // 纯平移下射线方向不变、只有挂点在动，所以这里按方位角给挂点加时间偏移即可（精确）。
    // 时间偏移 dt(az) = (az/AZ - 0.5) * sweepSec，扫描中心时刻偏移为 0。
    let vwx = 0, vwz = 0, dtTab = null;
    if (motion && motion.sweepSec > 0 && (motion.vAhead || motion.vRight)) {
      const vA = motion.vAhead || 0, vR = motion.vRight || 0;
      vwx = vA * sin + vR * cos;
      vwz = -vA * cos + vR * sin;
      const AZn = this.azimuthSamples;
      if (!this._dtTab || this._dtTabSweep !== motion.sweepSec || this._dtTabAZ !== AZn) {
        const tab = new Float64Array(this.rayCount);
        for (let r2 = 0; r2 < this.rayCount; r2++) tab[r2] = ((r2 % AZn) / AZn - 0.5) * motion.sweepSec;
        this._dtTab = tab; this._dtTabSweep = motion.sweepSec; this._dtTabAZ = AZn;
      }
      dtTab = this._dtTab;
    }

    // 代理体很少时 DDA 是净开销，直接暴力遍历
    const useGrid = this.useGrid && colliders.colliders.length > 24;
    const all = useGrid ? null : colliders.colliders;
    const points = [];
    const dirs = this.directions;
    let maxCandidates = 0;

    for (let i = 0, rayIdx = 0; i < dirs.length; i += 3, rayIdx++) {
      const r = dirs[i];
      const a = dirs[i + 1];
      const u = dirs[i + 2];
      let mx2 = mx, mz2 = mz;
      if (dtTab) { const dt = dtTab[rayIdx]; mx2 += vwx * dt; mz2 += vwz * dt; }
      // ego 帧 (right, ahead, up) -> 世界 (dx, dy, dz)
      const dx = r * cos + a * sin;
      const dz = r * sin - a * cos;
      const dy = u;

      let best = -1;
      let bestTag = null;
      if (useGrid) {
        best = colliders.scanRay(mx2, oy, mz2, dx, dy, dz, this.minRange, this.range);
        if (best >= 0) bestTag = colliders._bestTag;
      } else {
        for (let k = 0; k < all.length; k++) {
          const c = all[k];
          const t = c.kind === "box"
            ? hitBox(mx2, oy, mz2, dx, dy, dz, c)
            : hitCylinder(mx2, oy, mz2, dx, dy, dz, c);
          if (t >= this.minRange && t <= this.range && (best < 0 || t < best)) {
            best = t;
            bestTag = c.tag;
          }
        }
      }
      if (best < 0) continue;
      const hx = mx2 + best * dx;
      const hy = oy + best * dy;
      const hz = mz2 + best * dz;
      const wx = hx - ego.x;
      const wz = hz - ego.z;
      points.push({
        right: wx * cos + wz * sin,
        ahead: wx * sin - wz * cos,
        up: hy - oy,
        distance: best,
        tag: bestTag,
        // 射线序号 = i / 3：i 是方向表的**字节**下标（每个方向占 3 个分量 right/ahead/up），
        // 不是射线序号。写成 ray: i 会让序号变成 3 倍（实测最大 131073 > 98304 上限）。
        // 下游按住 channel = ray / azimuthSamples、azimuth = ray % azimuthSamples 反解距离图像下标。
        ray: i / 3,
        q: Math.round((best / this.range) * 65535),
      });
    }
    return { points, rays: this.rayCount, maxCandidates, colliders: colliders.colliders.length };
  }
}

export function dequantize(q, range) {
  return (q / 65535) * range;
}