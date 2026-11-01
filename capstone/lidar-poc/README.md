# LiDAR 隔离 PoC（可运行）

回答 `01-review.md` R3：**「LiDAR raycast 会打到调试几何」怎么规避。** 要求是「都是虚拟的软件，总有办法」——这里是办法，而且带测量。

```powershell
cd capstone\lidar-poc
npm install
node test-lidar.mjs      # 17 项断言
```

## 三个机制（按重要性排序）

### 1. LiDAR 不用渲染网格，只用**独立的代理碰撞体**（根本解法）

不是「在渲染场景里把杂质过滤掉」，而是**让杂质根本不进入射线检测的输入集合**。

```
渲染侧：Three.js 网格  ── 随便 LOD / 剔除 / 装饰 / 重建，与感知无关
感知侧：LidarColliderSet（OBB / 圆柱代理体）  ── 只由「模拟器认为是实体的东西」构成
```

代理体的数据是现成的：JevPilot `src/collisions.js` 的 `collisionPose()` 已经为每个建筑/车辆/行人给出
`{ x, z, heading, width, depth }`。**LiDAR 世界与碰撞世界共用同一份 footprint**，天然一致。

实测性质（`test-lidar.mjs` 第 4 节）：把渲染物体全部 `visible = false`，点云逐点不变；**把整个渲染场景 `scene.clear()`，点云仍然逐点不变。**

### 2. 调试/GT 可视化移到 `LAYER.DEBUG`（默认层 0 之外的层）

`THREE.Raycaster.js:244` 只检查 `object.layers.test(raycaster.layers)`，而 `new THREE.Raycaster()` 的层掩码默认只有 layer 0（实测 `mask === 1`）。

- 今天 JevPilot 里 `destination`（终点旗）、`sensorCone`、`RoadVectors`（候选轨迹线）、`CrashEffects` 全在默认层 0 ⇒ **默认射线检测会命中它们**（实测命中 `sensor_cone`、`candidate_lines`、`debris`）。
- 把它们移到 layer 1 之后，同一个 `naiveScan()` 只命中 `ground`、`vehicle`。

⚠️ 但这是**隐式机制**：任何人写一句 `raycaster.layers.enableAll()`，或者新加一个忘了设层的 HUD 网格，污染就回来了。所以它只作为**第二道防线**，第一道防线是代理体集合。

### 3. 空间网格 + 二维 DDA + 早退（性能）

代理体方案如果实现得笨，会比渲染网格还慢。三次迭代的实测（32 线 x 1024 方位，城市尺度 181 个代理体）：

| 实现 | 城市尺度 | 说明 |
|---|---:|---|
| 逐个用 `THREE.Raycaster` 打 `Mesh` | 65.5 ms（仅 3 个网格） | 每条射线每个网格一次 4x4 矩阵求逆 + 三角形遍历 |
| 自解 slab / 二次方程，遍历全部代理体 | 81.2 ms | 32768 x 181 ≈ 5.9M 次求交 |
| + 均匀网格（Map + 字符串键） | 40.1 ms | 网格对了，但哈希与字符串键太贵 |
| + 扁平 CSR 网格（Int32Array，无哈希） | 23.5 ms | |
| + 每射线 DDA 早退 | **8.9 ms** | 最终版本 |

早退是有严格依据的：`t` 是二维投影距离，命中距离是三维距离，恒有 `3D >= 2D`。所以「已找到命中 `best`，且下一格入口的二维距离已大于 `best`」时，之后的格子不可能产生更近的命中，可以直接停。

配置扫描（中位数，5 次）：

| 配置 | 射线数 | 稀疏场景 | 城市尺度 | 命中点 |
|---|---:|---:|---:|---:|
| 32 线 x 1024 | 32768 | 8.1 ms | 8.9 ms | 29978 |
| 32 线 x 512 | 16384 | 1.6 ms | 4.2 ms | 15004 |
| 16 线 x 1024 | 16384 | 2.5 ms | 3.8 ms | 14710 |
| **16 线 x 512（推荐默认）** | 8192 | 1.3 ms | 1.9 ms | 7364 |

## 断言清单（17 项，全部通过）

| # | 断言 | 结果 |
|---|---|---|
| 1 | 现状下 LiDAR 会打到调试/GT 几何（**问题真实存在**） | 命中 `sensor_cone`、`candidate_lines`、`debris` |
| 2 | 分层后不再命中任何 GT 几何 | 只剩 `ground`、`vehicle` |
| 3 | 分层是隐式机制（默认掩码 = layer 0） | `mask=1` |
| 4 | 代理体集合只含真实世界几何 | `ground, building, vehicle` |
| 5 | 点云非空 | 2209/2880 射线命中 |
| 6-7 | `visible=false` / 清空场景后点云逐点不变 | 通过 |
| 8 | 正前方 30 m 车头面回波落在 **30.000 m** | 通过 |
| 9 | 车辆回波 `right` 在车宽范围内 | max 0.503 m |
| 10 | 360 度覆盖生效（车后方向有地面回波） | 最远 19.4 m |
| 11 | 所有点距离不超过量程 | max 57.39 m |
| 12 | uint16 量化往返误差 <= range/65535 | 0.57 mm |
| 13-14 | 吞吐（32x1024 <= 25 ms；16x1024 <= 12 ms） | 8.9 / 3.8 ms |
| 15 | 正对车辆前表面回波 = 27.70 m | 27.70 m |
| 16 | **横穿车辆（heading 90 度）前表面回波 = 29.05 m** | 29.05 m |
| 17 | 自车朝向 90 度时，前方车辆距离仍为 27.70 m | 27.70 m |

> **第 15-17 项是补的回归断言。** 它们对应一个真实 bug：`hitBox` 最初**只把位置旋转到盒子局部坐标，忘了旋转射线方向**。
> 盒子与世界轴对齐时（也就是本 PoC 最初那几个用例）完全看不出问题，一旦自车朝向非 0 或物体是斜的就会得到完全错误的结果。
> 这个 bug 是在 `../bev-poc/` 用真实城市场景渲染时才暴露的——见 `../bev-poc/README.md` 第六节。

## 集成到 JevPilot 的落点

| 文件 | 改动 |
|---|---|
| `src/sensors/lidar.js` | 新增：本 PoC 的 `LidarColliderSet` + `LidarSensor` |
| `src/scene.js:786-797` | `destination` 移到 `LAYER.DEBUG` |
| `src/scene.js:841-851` | `sensorCone` 移到 `LAYER.DEBUG` |
| `src/scene.js:852-853` | `CrashEffects`、`RoadVectors` 根节点移到 `LAYER.DEBUG` |
| `src/scene.js:294` | 新增 sensor camera，`camera.layers.set(LAYER.WORLD)`；主相机 `layers.enable(DEBUG)` |
| `src/scene.js:build()` | 建 `LidarColliderSet`：静态（建筑/地面/杆）只建一次；动态（车辆/行人/自车）每 tick 更新 `collisionPose()` |
| `src/simulation.js` | 导出静态世界几何与动态实体列表供建代理体（复用现有 `world` / `traffic` / `pedestrians`） |

## 诚实的限制（要写进作业说明）

1. **代理体是简化世界**：LiDAR 看不到树叶、雨棚、路缘细节、悬空物。这是刻意的教学简化——它保证「看到的就是碰撞世界」，但也意味着 **camera 与 LiDAR 的信息集并不严格一致**（相机能看到树冠，LiDAR 只看到树干圆柱）。若将来要更真实的回波，用 `three-mesh-bvh` 对一套**只含世界几何的专用网格集**加速，仍然不要碰渲染场景。
2. **建筑只有轮廓盒**：`world.js` 的建筑本来就是盒子，所以这一层没有额外损失；但若将来引入非盒状建筑，需要扩展代理体类型。
3. **本 PoC 在 Node 上跑**（three.js 的数学部分不需要 WebGL）。浏览器里还要验证与渲染帧的时序关系（不要在同一帧里既渲染又跑 32k 射线，建议 LiDAR 降频到 5-10 Hz 并分帧）。