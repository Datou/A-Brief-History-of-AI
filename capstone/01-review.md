# AI Driving Arena 落地评审

> 评审对象：《AI Driving Arena 自动驾驶模型教学与竞技平台项目计划书》
> 评审方式：**对上游仓库做真实代码审计**，而不是照着计划书的描述推演。
> 审计基准：`standardagents/jevpilot` @ `main` = `e1beeb13b9a928fb76f167f86af584f4ce9cf180`（2026-09-17，**单 commit 仓库**）
> 本地审计副本：`_audit/jev`（blobless + sparse，仅源码）
> 立场：这是**「人工智能简史」课程最后的大作业（capstone）**，不是创业产品。评审标准是「一个高中生在一学期内能否真的走完 采数据 -> 训练 -> 闭环 -> 比赛」。

---

## 0. 一句话结论

**技术路线成立，而且比计划书预期的还乐观一些**：JevPilot 已经具备世界种子化、测试覆盖、候选轨迹 rollout、背景 worker——计划书里担心的「确定性重放」大部分已经存在。

**但有 4 件事会在开工第一周就把项目卡死，而计划书都没写**：

1. **上游没有 License**（GitHub API `license: null`，根目录无 LICENSE，且仓库只有 1 个 commit）。**公开课程平台发布前必须拿到作者授权**，这是非工程阻塞项，等待时间不可控，必须第 0 天就发询问。
2. **课程首页已经把这个作业公开承诺给学生了，而且链接是死链**：`index.html:390` -> `interactive-assignments/driving-interactive.html`，该文件不存在。你要做的是**兑现已发布承诺**，不是从零规划一个 10 周研究项目。
3. **浏览器主循环是墙钟变步长，重放必然不确定**（`src/main.js`）。计划书 Phase 0 的 PoC 4 在当前代码下会直接失败。
4. **Jev 不是本地模型，是 `api.standardagents.ai` 上的付费、`jev-latest`、需要登录的远端 API**。它不能离线跑、不能保证版本可复现、不能用来给 100 个学生批量跑隐藏评测。计划书把 Jev 当「Planning Track baseline」是合理的，但**不能当实时比赛选手**。

---

## 1. 已核实的事实（带证据）

### 1.1 上游仓库

| 事实 | 证据 | 对计划的影响 |
|---|---|---|
| 无 License，`license: null` | GitHub API `/repos/standardagents/jevpilot`；根目录无 LICENSE | **发布阻断项**。资产有单独授权（`public/textures/LICENSE.md`、`public/models/*/LICENSE.txt`、`ATTRIBUTION.md`），但**代码没有** |
| 单 commit、无 release、无 tag、41 star / 8 fork | `git rev-list --count HEAD` = 1；commit date 2026-09-17 | 上游是 demo 级产物，不是维护中的库。必须 **pin 死 commit**，否则一次上游改动就能让课程作业全挂 |
| 栈：Vite 8 + three 0.183 + lucide；devDeps: wrangler 4 + @playwright/test | `package.json` | 纯前端 SPA，构建复杂度低，适合课程 |
| 测试：`npm test` = `node --test tests/*.test.js`，7 个测试文件 | `package.json`、`tests/` | 重构有安全网，Phase 1 可以放心动刀 |
| 三个世界：`city`（Skylane City）/ `town`（Small town）/ `highway`（Interstate 08）；`?seed=` 可指定 | README、`src/main.js`（`?world=` 别名 `suburb->town`、`country->highway`） | **Training/Validation/Competition 三档地图的最小版本已存在**，不需要新写地图系统 |
| **已有 seeded PRNG**：`rng(seed)` | `src/math.js:11`；`Simulation(seed,type)` 用 `rng(seed+51)`、`rng(seed+9173)`；`src/world.js:32`、`src/highway.js:189`、`src/crash-effects.js:39` 同样种子化 | **确定性重放的基础已具备**。`Math.random()` 只用于「没给 seed 时随机挑一个种子」 |
| **种子可复现性已被测试覆盖** | `tests/road-recovery.test.js:77` 测试名 `random batches change while seeded runs remain reproducible`；`tests/simulation.test.js:7` 跑 100 个种子 x 每个世界；`tests/freeplay.test.js:95` 用种子 `[1,42,501,406772]` | 计划书 PoC 4 的风险**大幅下降**，只剩渲染循环这一环（见 R1） |
| 无 LiDAR、无相机采集、无录制、无 dataset 代码 | 全仓 grep `lidar|LiDAR|record|episode|toDataURL|readPixels|screenshot|dataset` 只命中 `src/road-vectors.js:277` 的 `label.dataset.vector`（DOM dataset） | 计划书「真正缺的是 Sensor Layer / Dataset Layer / Agent API / Evaluation Layer」**这一判断正确** |

### 1.2 Jev 的真实形态（计划书引用准确）

| 事实 | 证据 |
|---|---|
| Jev 是**远端付费 API**，不是本地模型 | `.env.example`：`TYPESAFE_API_KEY`、注释「USD per million tokens; TypeSafe launch pricing, September 14 2026」、`JEV_INPUT_PRICE=0.042`、`JEV_OUTPUT_PRICE=0`；`wrangler.jsonc`：`PLATFORM_URL=https://api.standardagents.ai`、`PLATFORM_PROJECT_ID` |
| 需要登录 + 额度 | README：「Sign in with Standard Agents for $0.25 of free Jev play credit」；`/api/decide` requires login session，**API key 只在服务端**；`wrangler.jsonc` 有 Durable Object `PlayAccount` + `AUTH_LIMITER` 20 次/60 秒 |
| 模型名是 `jev-latest` | `src/jev-request.js`：`return { request: { model: "jev-latest", state, questions }, ... }` |
| **Jev 的输入是纯结构化表格，完全没有图像/点云** | `src/jev-request.js` 的 `prepareJevRequest()`：`speed` / `limit` / `nav` / `road.boundaries`（左右路缘折线）/ `road.on_road` / `lane_offset` / `intersection`（含 `control`、`signal`、`bumper_to_line`、`stop_memory`）/ `traffic` 表（`id,type,right,ahead,speed,heading,relative_forward_speed`）/ `candidates` 表 / `recovery` / `navigation_choices`（整张路网图） |
| 决策频率 **250 ms（复杂）/ 650 ms（清晰）= 4 Hz / 1.54 Hz** | `src/jev-request.js` 的 `decisionInterval()`；README：「up to 4 times/second near turns or traffic, and about 1.5 times/second on clear roads」 |

> 计划书里「Jev 直接拿道路边界、附近车辆、信号灯等结构化真值」「请求频率最高约 4 次/秒、清晰道路约 1.5 次/秒」两条引用**经代码核实完全准确**。
> 计划书「原版 Jev 不能与 Camera-only 模型算作同一比赛组」的公平性判断**成立**。

### 1.3 候选轨迹机制（计划书想「继承并泛化」的东西，确认存在）

| 事实 | 证据 |
|---|---|
| 12 个候选，每次决策重新采样 | `src/planning.js:11` `CANDIDATE_COUNT = 12`；README：「samples fresh steering-and-speed combinations for each decision」 |
| 3 秒 horizon、60 步 rollout（20 Hz）、1.2 s 处评估 | `src/planning.js:12-14` `VECTOR_HORIZON=3`、`VECTOR_STEPS=60`、`EVALUATION_STEPS=24` |
| **候选已经产出未来轨迹点** | `src/planning.js:220` `projectVector()` 返回 `points[{x,z,heading,speed}]`（60 步）+ `evaluation` + `endHeading` |
| 候选已带完整预测指标 | `src/jev-request.js` 中每个候选带 `stays_on_road`、`max_offroad_fraction`、`stays_in_lane`、`returning_to_lane`、`collision_predicted`、`collision_object_id`、`collision_in_s`、`stop_line_after_m`、`crosses_stop_line`、`stop_at_line`、`route_progress_m`、`lane_error_m`、`heading_error_deg` |
| 候选有语义名字，与计划书 UI 草图一致 | `src/planning.js:287` `candidateName()` -> `Brake` / `Approach stop line` / `Left` / `Right` / `Straight` / `Reverse` |
| 候选生成 + 路网搜索在**独立 worker** | `src/background-planner.js`（`new Worker(...planner.worker.js)`，单 worker，8 s 超时，缓存键 `${epoch}:${type}:${seed}`）；README：「Candidate generation and route searches run in a background worker」 |
| 渲染端对选中轨迹做平滑混合（带时效） | `src/planning.js:259` `vectorWeights(answer, candidates, ageMs)`，`ageMs > 1800` 直接返回 `null` |

> 计划书里「candidate path 生成与显示、选中路径高亮、候选生成已放 background worker」**全部属实**。
> 结论：`DrivingAgent.act() -> trajectory` 与 `candidate_id -> trajectory` **两条路都不需要新写规划器**，只需要一个 ego 坐标转换层（公式见 `03-interface-spec.md`，已从源码推导并验证）。

### 1.4 GT 与感知（最需要小心的地方）

| 事实 | 证据 |
|---|---|
| 已有 `perception` 列表 + `sensorRange` | `src/simulation.js:1058-1089`（`scanScene()`） |
| **但它不是传感器，是「测距过滤后的真值」**：直接给出精确 `ahead_m`/`right_m`/`speed_mps`、红绿灯 `signal` 颜色、行人 `crossing` 状态，无遮挡、无噪声 | `src/simulation.js:1064-1083` |
| 决策时只取最近 10 个动态目标送给 Jev | `src/simulation.js:1116-1131`（`decisionState()`） |
| **整个 JS 运行时对学生代码完全开放** | 前端 SPA：任何在页面里跑的 agent 都能读到 `window.sim`、`sim.perception`、`sim.observation(true)` |

**这是计划书第三节「Simulator 知道真相，但 Student Agent 不知道真相」最大的落地陷阱**：只要 agent 是 JS（在页面内、或被 `import` 进页面），它就能绕过任何「规定只能看什么」的约定去读真值。**Sensor Track 的隔离必须是进程级的**（agent 跑在 Python 侧，只收到序列化过的 observation），不能是 JS 侧的君子协定。这一点反过来证明计划书选 `Browser <-> WebSocket <-> Python` 是对的——但要把「为什么必须这样」写进规范，否则学员一定会去读 `window.sim`。

### 1.5 渲染（Sensor Layer 的可行性）

| 事实 | 证据 |
|---|---|
| 只有一个 `WebGLRenderer`、一个 `PerspectiveCamera(52 度, 0.1, 1200)` | `src/scene.js:279`、`src/scene.js:294` |
| **没有** `preserveDrawingBuffer`，**没有** `WebGLRenderTarget`，**没有** `readRenderTargetPixels` | 全仓 grep 无命中 |
| 画质档位是**固定常量**、不是自适应 | `src/render-profile.js`：`pixelRatio: 1.5, antialias: true, shadowSize: 2048, detailedFoliage: true, leafCards: 120, anisotropy: 8` |
| 场景里**混着调试/GT 可视化**：`sensorCone`（半透明锥体，`scene.js:841-851`）、`impacts`（`CrashEffects`，852）、`vectors`（候选轨迹线，853）、`destination`（圆环+杆+旗，786-797，1083 行有动画） | 全在**同一个 `THREE.Scene`** 里 |
| 每帧做 170 m 距离剔除 | `src/scene.js:1003-1005`：`o.visible = Math.hypot(...) < 170` |
| 车体内部几何会被隐藏 | `src/scene.js:1021`：`mesh.visible = !insideCar` |
| 有雾：`Fog("#b7c6d0", 230, 1050)` | `src/scene.js:329` |
| 已有「传感器范围可视化」开关 | `src/scene.js:1080`：`this.sensorCone.visible = this.showSensors` |

---

## 2. 技术风险清单

分级：**P0 = 不解决就做不下去 / P1 = 会显著返工 / P2 = 影响体验或效率**

### R1（P0）变步长主循环 -> 重放不确定，比赛无法公平复核

```js
// src/main.js
const dt = Math.min((now - lastNow) / 1000, 0.2);
const steps = Math.max(1, Math.ceil(dt / 0.025));
for (let i = 0; i < steps; i++) sim.step(dt / steps);
```

`dt` 来自真实帧间隔，子步长 `dt/steps` 落在 `(0, 0.025]` 区间内且每次都不同。同一 seed + 同一串动作，在 60 Hz / 120 Hz / 卡顿机器上结果不同。

- 而 `sim.step(dt)` 本身是 dt 参数化的，并且自己 `dt = Math.min(dt, 0.05)`（`src/simulation.js:476-489`）；
- 红绿灯是 `this.time` 的纯函数（`signalState(node, this.time, approach)`），行人推进是 `p.progress += dt * 3.8`——**全部 dt 驱动**；
- 测试里已经在用固定 `sim.step(0.05)`（`tests/simulation.test.js:125,153,187,190,279`）。

**结论：这不是「重建确定性」，而是「把主循环换成固定步长累加器」**：物理与 render 解耦，`FIXED_DT = 1/60`，设 `maxSubSteps` 上限，渲染用插值。改动小、收益极大。

**必做验收**：同一 seed + 同一 `actions.csv` -> 两次回放的位置序列逐点一致（写成 `npm run replay:check` 断言）。

### R2（P0）传感器相机会把 GT 拍进去

`destination`（目标旗）、`sensorCone`、候选轨迹线、`CrashEffects` 全在 `this.scene` 里。用一个 `PerspectiveCamera` 渲染同一个 scene，相机就能看到「终点在哪」「车打算往哪走」。这就是把答案印在试卷上。

**修法**：`THREE.Layers` 分层——世界几何在 layer 0，所有调试/GT 可视化移到 layer 1；sensor camera 只 `camera.layers.set(0)`，主相机 `enable(1)`。加一条单测：断言 sensor camera 的 `layers.mask` 不包含调试层。**必须在 Phase 2 第一条就做**，否则之前采集的数据全部作废——标签泄漏是「静默污染」，最难发现。

### R3（P0，已解决）LiDAR raycast 会打到调试几何

> **更正**：本条初版写的「`Raycaster` 默认跳过 `visible === false` 的对象，点云被 170 m 渲染剔除静默截断」**是错的**。
> 实测依据：`three@0.186` 的 `src/core/Raycaster.js:240-264`，`intersect()` 只检查 `object.layers.test(raycaster.layers)`，**完全不检查 `object.visible`**；
> `lidar-poc/test-lidar.mjs` 第 6-7 项断言也确认：把渲染物体全部 `visible = false`、甚至 `scene.clear()`，点云逐点不变。
> 两条路径的语义**不同**，别混：
> - **渲染路径**检查 `object.visible` ⇒ 170 m 剔除确实影响**相机画面**（但雾在 230 m 才开始，量程内无实际影响）
> - **射线路径**不检查 `object.visible` ⇒ 不影响 **LiDAR**

真正的问题是前一半：**调试/GT 可视化与渲染世界同层，默认射线检测会命中它们**。实测命中 `sensor_cone`、`candidate_lines`、`debris`。而 `sensorCone` 是一个 80-120 m 的半透明锥体——它会凭空造出一整圈虚假回波。

**已解决，带测量**：见 `lidar-poc/`（14 项断言全通过）

| 机制 | 效果 |
|---|---|
| **独立代理碰撞体**（推荐，根本解法）：LiDAR 不用渲染网格，只用复用 `src/collisions.js` `collisionPose()` 的 OBB / 圆柱代理体 | 与渲染管线彻底解耦：清空场景点云不变；性能 8.9 ms（32 线 x 1024，城市尺度） |
| 调试可视化移到 `LAYER.DEBUG` | 默认射线/相机掩码只有 layer 0，自动排除；但属**隐式机制**，只作第二道防线 |
| 空间网格（扁平 CSR）+ 二维 DDA + 早退 | 81.2 ms → 8.9 ms |

对照：同一份数据用 `THREE.Raycaster` 逐网格求交，32768 射线实测 **65.5 ms**（仅 3 个网格）。
### R4（P1）没有任何离屏读回路径

没有 `preserveDrawingBuffer`，也没有 `WebGLRenderTarget` + `readRenderTargetPixels`。默认情况下 `canvas.toDataURL()` 在渲染帧结束后拿不到内容。另外 `render-profile.js` 是写死的 `pixelRatio 1.5` + `antialias: true` + `2048` 阴影——离屏按 1.5 倍超采样渲染会直接吃掉吞吐。

**修法**：单独一个 `WebGLRenderTarget`（640x360，不带 antialias）给 sensor camera，用异步回读（`readRenderTargetPixelsAsync` / PBO / `createImageBitmap`）避免管线停顿；**不要**为了采集打开主 canvas 的 `preserveDrawingBuffer`（会让主画面变慢）。采集编码放 Worker（`OffscreenCanvas` + `convertToBlob`）。

### R5（P0，架构性）JS 侧无法做 Track 隔离

见 1.4 末段。Sensor Track 的 agent 必须跑在 Python 进程里，observation 走白名单序列化。「不许读 GT」写成规范没用——`window.sim` 就在那儿。

**修法**：`observation` 由模拟器宿主侧构造并序列化；GT（`perception`、`world`、目的地、GT BEV）永不进入下发的 payload；隐藏评测跑在无法访问页面上下文的进程里（Python runner），并把「提交物」定义为模型权重 + manifest，而不是一段能碰 DOM 的 JS。

### R6（P0）Jev 是远端付费 `jev-latest`，不能当实时比赛选手

- **不可复现**：`model: "jev-latest"` 会漂移，今天的冠军路线明年可能不复现；
- **不可离线**：机房断网即失效，需要 `TYPESAFE_API_KEY` 与账号；
- **有额度与限流**：`$0.25` 免费额度、需登录、`AUTH_LIMITER` 20 次/60 秒；
- **延迟鲁棒性已经被上游「打补丁」证明是问题**：`src/main.js` 里 `/api/decide` 用 `AbortSignal.timeout(12000)`，收到决策时若 `now - started > 1800` 直接丢弃并重规划（`Jev decision expired before it arrived`），连续 3 次失败自动退出自动驾驶。

**修法**：

1. Phase 6 的 Jev 只做 **Planning Track 的离线 reference**：在固定场景跑一次、**把决策轨迹录成 trace 冻结**，之后比较学员模型就比这份 trace（公平、可复现、零成本、可离线）；
2. 想要「Jev 风格」的实时 baseline，就照它的**决策形态**自己写一个本地规则 agent（12 候选 + 打分选优，复用 `decisionOptions`/`projectVector`），而不是调用远端；
3. 计划书第六节列的 VLM（Qwen-VL）同理：**1-4 Hz 的 VLM 决策要录 trace 或跑本地推理**，不能进实时比赛回路。

### R7（P1）数据体量比计划书估算的大

按计划书默认（640x360、10-20 FPS）粗算：JPEG 约 40-60 KB/帧，20 FPS 下 **约 1 MB/s，10 分钟约 600 MB 图像**；LiDAR 若 32 线 x 1024 方位 = 32k 点，float16 也要约 196 KB/帧，同样 10 分钟约 2.3 GB。而计划书的目录结构是「一帧一个文件」——10 分钟就是 1-2 万个文件，`dataset[i]` 随机读会很难受。

**修法**：相机默认 **10 FPS**、JPEG q 约 80；LiDAR 降频（5 Hz）或用 `uint16` 量化 + 距离门限（80 m 外不存）；落盘用**分片**（tar/webdataset，或每 N 帧一个 npz），不要一帧一文件；episode 目录保留 `actions.csv` 作为唯一权威时间轴。

### R8（P1）「固定算力」与「统一评测服务器」在计划书里缺失

课程正文已经承诺：**「提交到统一评测服务器，在固定算力下跑不同测试集」**（`index.html:390`）。计划书只在 Phase 4/8 提到 leaderboard，没有提交物定义、没有算力配额、没有 runner。

**修法**：把「固定算力」定义为可执行规则，例如训练侧「单卡 <= 30 分钟训练预算 + 模型 <= 20 M 参数」；推理侧「每决策 tick 墙钟预算 <= 100 ms + 内存上限」；评测 runner 记录并公示每次决策耗时。**这是防止「谁的 GPU 好谁赢」的唯一抓手，必须比 BEV 分数更早定下来。**

### R9（P2）没有 GPU 的学生会被卡在 Phase 3

从头训 ResNet18 需要 GPU，而课是给高中生上的。

**修法**：官方 baseline 用**冻结 backbone + 预抽特征缓存**（把 640x360 降到 160x90 抽一次特征落盘，之后只训一个小 MLP/head），CPU 几分钟能出结果；把「微调 backbone」作为进阶选项。

### R10（P0，非技术）License 与上游稳定性

- 无 License 意味着法律上「保留所有权利」。**fork、修改、再发布课程平台都需要作者书面许可**。资产层的 CC0/CC BY 授权（`public/` 内）只覆盖模型贴图，不覆盖 `src/`、`server/`。
- 单 commit、无 release、无 semver，因此必须 pin `e1beeb13b9a928fb76f167f86af584f4ce9cf180` 并把源码 vendor 进课程仓库。

---

## 3. 与已发布课程正文的冲突（必须逐条裁决）

课程首页已经把作业写给学生看了（`index.html:388-391`）。计划书和这段已发布文字**有 5 处不一致**，必须选一边改，否则学员读到的和要求做的是两回事：

| # | 已发布的课程正文 | 计划书 | 建议裁决 |
|---|---|---|---|
| 1 | 「模型根据前视图和 BEV **输出转向和速度**」 | 统一输出 **trajectory**（理由：避免学员把时间花在 PID 调参上） | **采纳计划书**（教学上明显更优），但**必须同步改 `index.html:390` 的文字**，并把「直接输出转向/速度」保留为可选兼容输出 |
| 2 | 「提交到统一评测服务器，在**固定算力**下」 | 未提及算力预算 | **补上**（见 R8）。这是最重要的公平性杠杆 |
| 3 | 测试集含「**光照变化**、**雨雾噪声**」 | 十八节明确「第一期不做复杂天气系统」，隐藏评测只列 map/traffic/pedestrian/obstacle 随机 | **两者可以同时成立**：做**渲染层外观随机化**（雾浓度、雨丝粒子、太阳角度与曝光作为场景参数），不做天气物理。既兑现「泛化测试」的教学点，又不掉进十八节警告的坑 |
| 4 | 「根据前视图**和 BEV**」（BEV 是输入还是输出，含糊） | BEV 是**可选模型输出** | 明确写清：BEV 可作模型输出（被 BEV Score 评），也可作可选输入（GT BEV 只给 Planning Track）。**Sensor Track 不得把 GT BEV 当输入** |
| 5 | 「在浏览器仿真赛道里先人工驾驶采集数据……提交到统一评测服务器」 | 浏览器内模拟器 + Python WebSocket 运行时；无提交物定义 | 定义提交物 = 模型权重 + 推理入口 + manifest（版本/依赖/算力声明）。**这是 Phase 8 产品化的核心，不是收尾杂活** |

**另外**：`interactive-assignments/driving-interactive.html` 目前是**死链**。交付前建议先把课程正文的链接改成「即将开放」或加占位页，避免学生点进去 404。作业页还要遵守 `interactive-assignments/interactive-assignment-style-guide.md`（`body.canvas-assignment` + 作业类型类名、`.panel/.workflow/.stats/.legend/.btn`、桌面 1366x768 与移动 390x844 双视口检查）。

**教学衔接**：`student_unknown_concepts.md:140-156` 已列出第七单元 13 个「学生读不懂」的概念（点云、IPM/相机内参外参、LSS、camera-only BEV、体素化/柱状化/栅格化、外参标定/时间同步、冗余……）。**这正好就是这个 capstone 的教学大纲**：每个概念都可以在平台里变成一个可操作、可观察的实验（点云 -> LiDAR 点云开关；相机内外参 -> FOV/位姿可视化；BEV -> Model BEV 面板；时间同步 -> 采集时间戳；冗余 -> 安全刹车与 BEV Safety Score）。建议每个观测字段在作业页里都配一句「它是什么 / 为什么需要」。

---

## 4. 范围裁剪建议

计划书十八节的「第一期不做」清单是对的，但还不够狠。按「M1（第 4 周：自己开车采数据 -> 训 CNN -> CNN 能开）」倒推：

### 必须做（不做就没有 M1）

- 固定步长 + 可重放（R1）
- 分层隔离（R2/R3）+ Sensor Track 进程隔离（R5）
- 前视 RGB（单相机，640x360，10 FPS）+ LiDAR（单帧、360 度、32 线、80 m）
- Recorder：episode 目录 + 分片 + `actions.csv` 权威时间轴
- `DrivingDataset` + 冻结 backbone baseline
- Agent API（trajectory，ego 坐标，冻结）
- 闭环接入 + Racing 场景 + lap timer / collision / off-track
- 评测 runner + 固定算力规则（R8）

### 可以延后到 M2 之后

- Model BEV + BEV Score（含 Safety BEV Score）
- 多相机（front-left / front-right / rear）
- 候选轨迹概率与不确定度可视化（底层 `vectorWeights` 已有，接出来即可）
- Jev / Qwen track（改成 trace 冻结，见 R6）
- 隐藏地图 / 隐藏 seed 的自动化评测

### 第一期明确不做（同意计划书，并补充）

计划书十八节全保留，另加：

- **不做多智能体在同一进程内互斗**（JS 侧无隔离，见 R5）
- **不做实时 VLM 闭环**（延迟不可控，见 R6）
- **不做 LiDAR 光学噪声 / 真实 ISP**（符合计划书，但**要做渲染层外观随机化**以满足已发布课程承诺，见冲突 3）
- **不做「Model BEV 当作行业统一指标」的宣传**（计划书已自我提醒，保持住）

---

## 5. 行动项（按开始时间排序）

| 时间 | 行动 | 负责 | 完成判据 |
|---|---|---|---|
| **第 0 天** | 给上游作者发授权询问（明确请求 MIT/Apache-2.0，或至少「教学用途 + 可再发布」的书面许可） | 课程负责人 | 收到书面回复；**未收到前不公开发布任何 fork** |
| 第 0 天 | 把「固定算力」规则定稿（训练预算 + 推理预算） | 课程负责人 | 一页规则，学员可读 |
| 第 0 天 | 把 `interactive-assignments/driving-interactive.html` 链接改成「即将开放」或加占位页 | 前端 | 首页无死链 |
| 第 1 天 | vendor 上游源码并 pin `e1beeb13`，写入课程仓库 | 开发 | 仓库内有 `UPSTREAM.md` 记录 commit / 日期 / 授权状态 |
| 第 1-3 天 | PoC 1：`WebGLRenderTarget` + 异步读回，验证 640x360 @ 10 FPS 不掉主画面帧 | 开发 | 采集 60 s 图像序列，主画面 FPS 下降 < 5% |
| 第 1-3 天 | PoC 2：layers 隔离后 raycast LiDAR，验证不命中调试几何、不被 `visible=false` 截断 | 开发 | 点云无锥形/线状伪影；170 m 处目标有返回 |
| 第 3-5 天 | PoC 4：固定步长 + seed 重放断言 | 开发 | `npm run replay:check` 连续两次逐点一致 |
| 第 1 周内 | 裁决第 3 节 5 处冲突，同步改 `index.html:390` | 课程负责人 + 前端 | 课程正文与 `03-interface-spec.md` 一致 |

---

## 6. 附：审计方法与可复现命令

```powershell
# 只取源码的轻量克隆（仓库 27 MB，其中 20 MB 是不需要的贴图/模型）
git clone --depth 1 --filter=blob:none --no-checkout https://github.com/standardagents/jevpilot.git jev
cd jev
git checkout HEAD -- src server tests scripts docs package.json README.md vite.config.js
git rev-parse HEAD   # e1beeb13b9a928fb76f167f86af584f4ce9cf180
```

本次审计的关键证据文件：`src/jev-request.js`、`src/planning.js`、`src/simulation.js`、`src/scene.js`、`src/main.js`、`src/background-planner.js`、`src/math.js`、`src/render-profile.js`、`server/*`、`tests/*`、`package.json`、`wrangler.jsonc`、`.env.example`、`README.md`。