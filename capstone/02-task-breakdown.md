# AI Driving Arena 任务拆解（Phase 0-8）

> 配套文档：`01-review.md`（为什么这样拆）
> 面向：2 名主开发 + AI coding 辅助
> 原则：**每个任务都必须有可执行的验收判据**，没有判据的任务不写进里程碑。
> 命名：任务号 `P<阶段>-<序号>`，验收判据写成 `npm run` / 脚本 / 断言，而不是「看起来对了」。

---

## 0. 关键路径

```
P0 技术验证(1周) ──> P1 固定步长+分层+Agent API(1周) ──> P2 Sensor+Recorder(2周) ──> M1
                                                              │
                                                              └──> P3 SDK+CNN(1周) ──> M1
                                                                        │
                                                                        └──> P4 Racing(1周) ──> M2
                                                                                  │
                                                        P5 BEV(1周) / P6 VLM(1周) ──> P7 City NOA(2周) ──> M3
                                                                                          │
                                                                                          └──> P8 教学产品化(1周)
```

**唯一的真关键路径是 `P2 Sensor + Recorder`**。它同时被 Camera(LiDAR) 吞吐、分层隔离、数据体量三件事夹住（见 `01-review.md` R2/R3/R4/R7）。P2 一滑，M1 就滑，后面全滑。

**因此**：P5(BEV)、P6(VLM/Jev) 是**可以整段砍掉、作为选修**的。P5/P6 不阻塞 M3 的最小形态（M3 只需要「两条不同技术路线在同一隐藏场景闭环比赛」，CNN 与 candidate-selection 就够）。

---

## 1. 里程碑门禁（可测量）

### M1 — 第 4 周末（原计划第 4 周）

> 学生自己开 10 分钟 → 数据 → 训练 CNN → CNN 可以开。

| 判据 | 验收方式 |
|---|---|
| 连续人工驾驶 10 分钟不失帧、不崩溃 | `npm run record:soak`：输出实际采集帧数 / 目标帧数比值 >= 0.95，主画面 FPS 中位数下降 < 10% |
| 产出完整 episode，Python 可加载 | `python -c "from driving_arena import DrivingDataset; d=DrivingDataset('...'); print(len(d))"` 成功且 `len(d) > 5000` |
| 数据无 GT 泄漏 | `tests/no-leak.test.js`：断言 sensor camera `layers.mask` 不含 debug 层；断言 LiDAR raycast 目标集合 ⊆ 世界几何层；断言下发的 observation JSON 不含 `perception`/`world`/`destination`/`gt` 字段 |
| 同 seed 可重放 | `npm run replay:check`：两次回放位置序列最大偏差 = 0 |
| 训练 → 闭环可跑 | `python train_baseline.py` 在 CPU、<= 10 分钟内产出 checkpoint；`python drive.py --checkpoint ...` 在浏览器里连续行驶 >= 60 s 不撞 |
| 端到端可复现 | `npm run demo:m1` 一条命令跑完「加载 episode → 训练 → 闭环 60 s → 输出成绩 JSON」 |

**M1 不通过的信号**：如果第 4 周末你还在调 LiDAR 吞吐或图像编码，说明 P2 的范围没砍干净（先砍 LiDAR 频率、再砍分辨率、最后才砍 LiDAR 本身）。

### M2 — 第 5 周末（原计划第 5 周）

> 两名学生训练的模型，可以在同一 Racing 场景公平比赛。

| 判据 | 验收方式 |
|---|---|
| 同一赛道同一 seed，两个模型各跑 N 次 | `npm run eval:race -- --agents a,b --seed 42 --runs 5` 输出两份成绩 JSON |
| 成绩可复现 | 同一 agent + 同一 seed 连跑两次，lap time 偏差 = 0（重放确定性成立） |
| 计时与违规判定可信 | 单测覆盖：起点/终点/checkpoint 顺序、off-track 判定、碰撞判定（复用 `tests/collisions.test.js` 的思路） |
| 公平性声明 | 成绩 JSON 含算力声明（训练时长/参数量/每 tick 耗时） |

### M3 — 第 9 周末（原计划第 9 周）

> CNN、BEV、Qwen/VLM 等不同技术路线，可以在同一 City NOA 隐藏场景闭环比赛。

| 判据 | 验收方式 |
|---|---|
| 至少 3 个 agent 走同一接口 | `npm run eval:noa -- --agents cnn,bev,candidate --seed <hidden>` |
| 隐藏场景（未知 map seed / traffic seed / pedestrian seed / obstacle layout） | 评测用 seed 不出现在训练集里；评测前 agent 进程无法访问地图文件 |
| 评分完整 | Route Completion / Collision / Pedestrian collision / Red-light violation / Off-road / Wrong-way / Timeout / Travel time / Comfort 全部产出 |
| 无 GT 通道 | 隐藏评测在同一套 no-leak 断言下运行；提交物是权重 + manifest，不是 JS |

---

## 2. Phase 0 — 技术验证（第 1 周，5 天）

> 原计划给 2-3 天。**建议加到 5 天**，因为多了一件非工程事项（授权询问）和两件计划书没预料的 PoC（分层隔离、进程隔离）。

| 任务 | 交付物 | 验收判据 | 依赖 |
|---|---|---|---|
| P0-1 授权询问 | 发给作者的邮件/issue；`UPSTREAM.md` | 收到书面回复（无回复则记录「已询问，日期」并继续本地开发，**不公开发布**） | — |
| P0-2 pin + vendor | `vendor/jevpilot` @ `e1beeb13b9a928fb76f167f86af584f4ce9cf180`；`UPSTREAM.md` 记录 commit/日期/授权状态 | `git submodule` 或直接 vendor；`npm ci && npm test` 全绿 | — |
| P0-3 固定算力规则 | `docs/compute-budget.md` | 一页可读：训练预算、参数量上限、每 tick 推理上限、评测机器规格 | — |
| P0-4 冲突裁决记录 | `docs/CONFLICTS.md` | `01-review.md` 第 3 节 5 条冲突逐条写明裁决与理由 | — |
| P0-5 PoC 1：离屏相机读回 | `poc/offscreen-camera.mjs`（Playwright 驱动） | 640x360 @ 10 FPS 采集 60 s，落到磁盘；主画面 FPS 中位数下降 < 5%；无 readPixels 阻塞告警 | P0-2 |
| P0-6 PoC 2：LiDAR raycast | ✅ **已完成**：`capstone/lidar-poc/`（`lidar.js` + `test-lidar.mjs`） | 14 项断言全通过；32 线 x 1024 @ 城市尺度中位数 8.9 ms；点云零调试几何；清空渲染场景点云逐点不变 | — |
| P0-7 PoC 3：WebSocket 延迟 | `poc/ws-latency.mjs` + `poc/agent_server.py` | 单程延迟 p95 < 20 ms（本机）；连续 1000 tick 无丢包；断线重连有明确降级行为 | P0-2 |
| P0-8 PoC 4：固定步长重放 | 改 `src/main.js` 的累加器 + `npm run replay:check` | 同 seed + 同 `actions.csv` 两次回放**位置序列逐点一致** | P0-2 |
| P0-9 死链占位 | `interactive-assignments/driving-interactive.html` 占位页 | 首页链接不 404；占位页说明开放时间（**不依赖任何待裁决事项，可立即做**） | — |

**Phase 0 不要做**：不要开始写 Recorder；不要接 Python 训练；不要做 BEV。PoC 只回答「能不能」，不回答「好不好」。

---

## 3. Phase 1 — 模拟器平台化（第 2 周）

把 JevPilot 从「Jev 驾驶 Demo」变成「Agent-agnostic Simulator」。**做法是加适配层与边界，不是重写 `simulation.js`。**

| 任务 | 交付物 | 验收判据 | 依赖 |
|---|---|---|---|
| P1-1 固定步长主循环 | `src/loop.js`（累加器 + `FIXED_DT=1/60` + `maxSubSteps`） | `replay:check` 通过；`npm test` 全绿；120 Hz 屏与 60 Hz 屏结果一致 | P0-8 |
| P1-2 场景分层 | `src/layers.js`；`scene.js` 中 debug/GT 可视化移到 `DEBUG` 层 | 单测：`sensorCamera.layers.mask & DEBUG === 0`；`mainCamera` 两层都开 | — |
| P1-3 模块边界 | `src/platform/` 下的 `World` / `Simulation` / `Sensor` / `Agent` / `Evaluator` / `Renderer` 六个门面 | 每个门面只暴露白名单方法；`simulation.js`/`planning.js`/`routing.js`/`road-geometry.js`/`traffic-safety.js` 逻辑保持不变 | P1-1, P1-2 |
| P1-4 Agent API（JS 侧） | `reset()` / `step()` / `observe()` / `applyTrajectory()` / `getGroundTruth()` | 五个方法各有单测；`getGroundTruth()` **不在** observation 路径上，且只在 evaluator 侧可调用 | P1-3 |
| P1-5 HumanAgent | 把 WASD/触屏输入封装成 `Agent` 实现 | 人工驾驶走同一接口；手感与改动前一致 | P1-4 |
| P1-6 RuleAgent | `agents/rule-agent.js`：复用 `decisionOptions()` + 打分选优，**无网络** | 同 seed 下可完成一段城市路线；不依赖 Jev/网络 | P1-4 |
| P1-7 JevAgent（保留） | `agents/jev-agent.js`：包住现有 `/api/decide` 路径 | 保持原行为；**标记为 Planning-only，不参与比赛排名** | P1-4 |
| P1-8 回归 | `npm test` + `npm run replay:check` + `test:browser` | 全部通过；上游 7 个测试文件不因重构而失效 | P1-1..P1-7 |

**验收（对应计划书 Phase 1）**：`HumanAgent` / `RuleAgent` / `JevAgent` 能通过**同一个接口**开同一 seed 的车。

**Phase 1 不要做**：不要做相机/LiDAR（那是 P2）；不要动 `world.js`/`highway.js` 的地图生成；不要引入状态管理库。

---

## 4. Phase 2 — Sensor + Recorder（第 3-4 周）★关键路径

| 任务 | 交付物 | 验收判据 | 依赖 |
|---|---|---|---|
| P2-1 CameraSensor | `src/sensors/camera.js`：前视 RGB，FOV 可配（默认 90 度）、640x360、10 FPS、`WebGLRenderTarget` + 异步读回 | 连续 60 s 采集，帧间隔抖动 p95 < 30 ms；不阻塞主渲染 | P1-2 |
| P2-2 Camera 可视化 | FOV frustum overlay（复用 `sensorCone` 的开关模式） | UI 可开关；开关不影响采集结果 | P2-1 |
| P2-3 LidarSensor | `src/sensors/lidar.js`：从 `capstone/lidar-poc/lidar.js` 移植；独立代理碰撞体（复用 `collisions.js` 的 `collisionPose()`）、360 度、16 线 x 1024、80 m、`uint16` 量化 | 单帧中位数 <= 12 ms；零调试几何命中；与渲染管线解耦（`scene.clear()` 后点云逐点不变） | P1-2 |
| P2-4 LiDAR 可视化 | coverage overlay + point cloud（默认关闭） | 默认关闭；打开时点云与 Camera 视图几何一致 | P2-3 |
| P2-5 Observation 白名单 | `src/platform/observation.js`：唯一的下发构造点 | 单测：白名单外字段一律不出现在 JSON 里；`perception`/`world`/GT 有专门的反例测试 | P1-4 |
| P2-6 Recorder | `src/recorder/`：episode 目录 + `meta.json` + 分片 `camera/`、`lidar/` + `state/` + `actions.csv` + `gt/` | 10 分钟 episode 文件数 < 500（分片生效）；`actions.csv` 行数 = 采样 tick 数 | P2-1, P2-3 |
| P2-7 Episode manifest | `meta.json`：world type、seed、map version、sensor config、代码 commit、时间戳 | 每个 episode 可由 manifest 完全复现（同 seed 同配置重放一致） | P2-6 |
| P2-8 压力测试 | `npm run record:soak` | 10 分钟无丢帧、无内存泄漏（堆增长 < 50 MB）、总量在预期区间 | P2-6 |

**验收（对应计划书 Phase 2）**：学生连续驾驶 10 分钟 -> Record -> Stop -> 得到完整 dataset -> Python 可加载。**这是第一个真里程碑。**

**Phase 2 不要做**：不要做多相机；不要做 LiDAR 噪声模型；不要把 GT 写进下发 observation（`gt/` 只给训练与分析工具读）。

---

## 5. Phase 3 — Training SDK（第 5 周）

| 任务 | 交付物 | 验收判据 | 依赖 |
|---|---|---|---|
| P3-1 Python 包 | `training/driving_arena/`，`pip install -e .` | `python -c "import driving_arena"` 成功；依赖只有 numpy/torch/Pillow | P2-6 |
| P3-2 DrivingDataset | `DrivingDataset(path)`，`__getitem__ -> (rgb, lidar, state, target)` | 分片感知、随机读 1000 次 < 2 s；对损坏 episode 有明确报错 | P3-1 |
| P3-3 Agent SDK | `DrivingAgent` 基类 + `reset()`/`act(observation)`；本地回放 harness（不需要浏览器） | 用录制的 episode 离线跑通 agent，可断言输出轨迹形状 | P3-1 |
| P3-4 特征缓存 | `python cache_features.py`：160x90 + 冻结 backbone 抽特征落盘 | 10 分钟数据抽特征 <= 5 分钟（CPU） | P3-2 |
| P3-5 baseline 1 | RGB -> ResNet18(冻结) -> MLP -> 5 waypoints | CPU 训练 <= 10 分钟；验证集 ADE 有可观察下降 | P3-4 |
| P3-6 训练/验证脚本 | `train_baseline.py` + `evaluate.py`（ADE/FDE + 训练时长） | 产出 checkpoint + 指标 JSON | P3-5 |
| P3-7 闭环接入 | `drive.py`：WebSocket 连模拟器，闭环驾驶 | 浏览器里连续行驶 >= 60 s 不撞（同 seed 可复现） | P0-7 |

**验收（对应计划书 Phase 3）**：真正完成「我开的数据 -> 训练 -> AI 接管这辆车」。

**Phase 3 不要做**：不要做 Transformer/BEV/VLM；不要做超参搜索；不要追求指标好看——**故意不强的 baseline 才是好教学基线**。

---

## 6. Phase 4 — Racing MVP（第 6 周）

| 任务 | 交付物 | 验收判据 | 依赖 |
|---|---|---|---|
| P4-1 赛道 | 用现有 world 生成器产出一条闭合赛道（新 world type 或新 seed 配置），**不新写地图引擎** | 赛道可被 `routing.js` 规划出闭合圈；起终点明确 | P1-3 |
| P4-2 计分 | start / finish / checkpoint / lap timer / off-track / collision | 单测覆盖顺序判定与违规判定；边界情况（抄近道、反向）有反例测试 | P4-1 |
| P4-3 Leaderboard | 本地 JSON 排行榜（含算力声明） | 同一 agent 同 seed 连跑两次成绩一致 | P4-2 |
| P4-4 UI | speed / lap time / trajectory / map / navigation | 复用 `interactive-theme.css`；桌面 1366x768 与移动 390x844 双视口检查通过 | P4-2 |
| P4-5 评测 runner | `npm run eval:race`：批量跑 N 次、输出成绩 JSON | 两个 agent 一条命令出对比结果 | P4-3 |

**验收（对应计划书 Phase 4）**：**第一个公开 Demo**——两个学生各自采数据、各自训模型、同赛道比赛。

**Phase 4 不要做**：不要做多圈耐久/油耗/轮胎；不要做联网对战。

---

## 7. Phase 5 — BEV 阶梯（第 7 周，**可整段砍为选修**）

> 完整设计见 `07-bev-curriculum.md`。核心变化：**BEV 不是装饰性输出，而是两段式训练里的因果瓶颈**（planner 只看自己的 BEV）。
> 台阶顺序按「每爬一级都能看见一个具体现象变好」排列，B0 零训练、十分钟能出结果。

| 任务 | 交付物 | 验收判据 | 依赖 |
|---|---|---|---|
| P5-0 GT BEV 与可观测域 | `src/gt/bev-rasterize.js` + `src/gt/observability.js`；数据集只存**矢量标签**（物体位姿 + 道路折线） | 同 seed 可复现；三域划分有单测；相机域实测比例（71.2% / 23.4%）与 `bev-poc/visible-domain.mjs` 一致 | P1-3 |
| P5-1 BEV 协议 v1 | `docs/bev-protocol.md` + 校验函数 + 重采样器 | 网格自由但评分统一；非法网格明确报错；`unknown` 语义有测试 | P1-4 |
| P5-2 B0：IPM baseline | `training/baselines/ipm.py`（核心约 10 行） | 平路 drivable IoU >= 0.5；**且在有车/有人处可视化失败**（教学要求，不是 bug） | P5-0 |
| P5-3 B1：距离剖面 + pseudo-LiDAR | `training/baselines/depth_profile.py` | 距离 MAE <= 2 m（10-40 m）；pseudo-LiDAR BEV 明显优于 B0 | P5-0, P3-4 |
| P5-4 B2：直接 BEV 头 | `training/baselines/bev_head.py` + 特征缓存脚本 | 可见域 drivable IoU >= 0.7、vehicle IoU >= 0.3；CPU 单 epoch <= 30 s | P5-3 |
| P5-5 B3/B4：LiDAR 与融合 | `training/baselines/bev_lidar.py` / `bev_fusion.py` | B3 vehicle IoU >= 0.6；B4 同时高于 B2 与 B3 单模态 | P5-4, P2-3 |
| P5-6 B5/B6：时序与多任务 | `bev_temporal.py` / `bev_multi.py` | BEV-推断 相对 B2 提升 >= 10%；多任务 ADE 不劣于单任务 | P5-5 |
| P5-7 级联误差实验 | `training/experiments/cascade.py` | 产出「GT BEV 上限 vs 自己 BEV」两个闭环成绩，写入成绩 JSON | P5-4, P4-5 |
| P5-8 覆盖率报告与分项榜 | 采集端场景打标 + `coverage_report.py` + 四个分项榜 | 报告能指出覆盖率 < 1% 的场景；数据效率榜可复算 | P2-7, P4-3 |

**验收（对应计划书 Phase 5）**：学生能回答「**我的模型为什么撞**」，而不只是「我的模型撞了」——靠 P5-6 的级联误差实验给出数字。

**Phase 5 不要做**：不要把 BEV 分数当作驾驶比赛成绩（计划书已自我提醒，保持住）；不要要求相机路线填满全网格（见 `03-interface-spec.md` 第 6.2 节）。
## 8. Phase 6 — VLM / Jev / Candidate Selection（第 8 周，**可整段砍为选修**）

| 任务 | 交付物 | 验收判据 | 依赖 |
|---|---|---|---|
| P6-1 Jev trace 冻结 | `baselines/jev/trace-<scenario>.json`（含每次决策的输入哈希、选中候选、概率、延迟、成本） | 同一场景重放 trace 结果确定；**不产生任何网络调用** | P1-7 |
| P6-2 Planning baseline（正式） | `RuleAgent` 升级为正式 Planning Track baseline（**零风险的保底方案，必须先做**） | 离线可跑完整评测，零成本、零网络 | P1-6 |
| P6-7 本地小模型决策（见 `04-jev-replacement.md`） | 并行约束解码 + Qwen2.5-7B-Instruct(4bit) 输出 `motion`/`vector` | 与 Jev trace 选择一致率 >= 60%；单次决策 <= 650 ms（4090）；显存 <= 8 GB；零网络调用 | P6-1, P6-2 |
| P6-3 Qwen-VL agent | 本地推理或为固定场景录 trace | 推理延迟可测量；1-4 Hz 决策下有明确降级策略 | P3-3 |
| P6-4 candidate 输出模式 | Agent 可返回 `candidate_id` + `probabilities`，平台转成 trajectory | 单测：candidate_id 非法时明确报错；概率和不为 1 时的处理有定义 | P1-4 |
| P6-5 UI | `Left 17% / Straight 68% / Right 11% / Brake 4%` + reasoning/debug | 与 `candidateName()` 语义一致；不显示 GT | P6-4 |
| P6-6 频率分层 | sensor 10-20 Hz / trajectory 5-10 Hz / VLM 1-4 Hz / controller 30-60 Hz；超时与时效规则 | 单测：决策过期（参考上游 1800 ms 语义）时保持上一动作并标记 stale | P6-3 |

**Phase 6 不要做**：**不做实时 VLM 闭环比赛**；不把远端 Jev 当选手（见 `01-review.md` R6）。

---

## 9. Phase 7 — City NOA（第 9-10 周）

| 任务 | 交付物 | 验收判据 | 依赖 |
|---|---|---|---|
| P7-1 场景库 | blocked lane / traffic jam / pedestrian crossing / traffic light / unprotected turn / lane change / construction / wrong lane recovery / highway merge | 每个场景一个可复现 seed + 一个单测（场景确实会发生） | P4-1 |
| P7-2 地图三档 | City A / City B / Hidden City（**优先用 seed + 参数实现，而不是新写地图**） | 隐藏档 seed 不进训练集；有脚本校验不重叠 | P4-1 |
| P7-3 NOA 评分 | Route Completion / Collision / Pedestrian collision / Red-light violation / Off-road / Wrong-way / Timeout / Travel time / Comfort | 每项指标有反例单测；总分为「安全优先、然后才是快」的排序 | P7-1 |
| P7-4 外观随机化 | 雾浓度 / 雨丝 / 太阳角度与曝光作为场景参数（**渲染层，不做天气物理**） | 同一 seed 下外观可变、几何不变；重放确定性不受影响 | P2-1 |
| P7-5 隐藏评测 runner | `npm run eval:noa -- --hidden` | 成绩 JSON 可复现；agent 无 GT 访问（no-leak 断言在评测流程内执行） | P7-3 |

**验收（对应计划书 Phase 7）**：`cnn` / `bev` / `candidate` 三条路线在隐藏 City NOA 场景闭环比赛。

---

## 10. Phase 8 — 教学产品化（第 10 周）

| 任务 | 交付物 | 验收判据 | 依赖 |
|---|---|---|---|
| P8-1 Replay | 录制 + 回放 + 时间轴 + 轨迹/GT 叠加 | 同一 seed + actions.csv 回放与原驾驶一致 | P1-1 |
| P8-2 提交与评测 | 提交物格式（权重 + 推理入口 + manifest）+ 评测脚本 | 一个没参加过开发的助教能按文档跑完一次评测 | P0-3 |
| P8-3 dataset 管理 | episode 索引、版本号、清洗脚本、训练/验证/比赛切分 | 切分不泄漏（同 map seed 不跨切分） | P2-7 |
| P8-4 安装 | 一键安装脚本（Node + Python + 依赖 + 模型资产） | 干净机器 <= 30 分钟装好并跑通 Lesson 1 | P8-2 |
| P8-5 错误提示 | 常见失败（无 GPU / 版本不符 / 数据缺失 / 模型输出形状错）有中文可读提示 | 每个错误码有对应文案与修复建议 | P8-2 |
| P8-6 课程作业页 | 10 个 lesson 页面，遵守 `interactive-assignment-style-guide.md` | 双视口检查通过；首页链接不再 404 | P8-1..P8-5 |

---

## 11. Lesson 与「学生读不懂的概念」映射

`student_unknown_concepts.md:140-156` 列出的第七单元难点，正好可以逐条变成平台里的可操作实验。**建议 Lesson 顺序**：

| Lesson | 主题 | 对应平台功能 | 消解的概念 |
|---|---|---|---|
| 1 | 采数据 | Recorder、episode 目录、actions.csv | 时间同步、外参标定（先看到问题） |
| 2 | CNN 模仿驾驶 | `DrivingDataset` + 冻结 backbone baseline | 模仿学习、闭环控制 |
| 3 | 闭环 | WebSocket 运行时、decision tick、stale | 闭环控制、延迟 |
| 4 | Dataset Shift | 外观随机化、隐藏 seed | 泛化、过拟合 |
| 5 | LiDAR | 点云开关、coverage overlay、量化 | 点云、体素化/柱状化/栅格化 |
| 6 | BEV | Model BEV 面板、BEV Score | BEV、camera-only BEV、LSS |
| 7 | Sensor Fusion | RGB + LiDAR 融合 baseline | 通道权重、融合 |
| 8 | VLM | Qwen-VL agent、candidate selection | VLA、RT-2 类模型 |
| 9 | Racing | 赛道、计分、排行榜 | 指标设计、公平性 |
| 10 | City NOA | 场景库、NOA 评分、隐藏评测 | 长尾、冗余、工业级感知栈 |

**注意**：计划书把 Lesson 9/10 放在 Racing/City NOA，但按上面的映射，**Lesson 4（Dataset Shift）应该早点上**，因为它是学生第一次「模型在训练集好看、在新场景翻车」的震撼体验，放在学期中段比放在最后更有教学价值。

---

## 12. 工期风险与裁剪顺序

| 风险 | 触发信号 | 裁剪顺序（从先砍到最后砍） |
|---|---|---|
| 离屏相机吞吐不达标 | PoC 1 主画面 FPS 下降 > 15% | 降分辨率（640x360 -> 480x270）-> 降 FPS（10 -> 5）-> 关闭 antialias/阴影 -> 采集与渲染分帧 |
| LiDAR raycast 太慢 | 单帧 > 30 ms | 降到 16 线 -> 降方位分辨率 -> 降到 5 Hz -> **砍 LiDAR，只留 RGB（Vision Track 先行）** |
| WebSocket 延迟不稳 | p95 > 100 ms | 决策降到 5 Hz -> 本地同机降级为 stdin/stdout -> 允许 agent 输出更长的轨迹（减少往返） |
| 数据体量失控 | 10 分钟 > 1.5 GB | 相机降到 5 FPS -> JPEG q 降到 60 -> LiDAR uint8 量化 + 60 m 门限 |
| 时间不够 | 第 4 周 M1 未达 | 砍 P5(BEV)、砍 P6(VLM)、砍多相机、砍 NOA 场景数（保 4 个） |
| 授权未拿到 | 作者无回复 | **不公开发布**；课内本地使用；准备「自研最小仿真」作为 Plan B（成本高，见 R10） |

---

## 13. 每个阶段都要跑的固定检查

```powershell
npm test                  # 上游 7 个测试文件不能退化
npm run replay:check      # 确定性重放
npm run no-leak           # GT 泄漏断言（相机层 / LiDAR 层 / observation 白名单）
npm run test:browser      # 上游 Playwright 检查
```

**这四条命令是「平台还活着」的最小证据。任何一次提交让其中一条变红，都不算完成。**