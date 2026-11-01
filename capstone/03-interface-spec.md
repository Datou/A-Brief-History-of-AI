# Driving Arena Agent / Trajectory 接口规范（v1 冻结草案）

> 状态：**草案，需要在 Phase 1 结束前冻结**（计划书第四节：这个接口应该在项目第一阶段就固定下来）。
> 依据：`standardagents/jevpilot` @ `e1beeb13b9a928fb76f167f86af584f4ce9cf180` 的实际实现（`src/planning.js`、`src/jev-request.js`、`src/simulation.js`）。
> 变更规则：冻结后任何改动 -> 版本号 +1；旧版本至少保留一个学期的评测能力（学生的 checkpoint 不能因为接口改动而作废）。

---

## 1. 设计原则

1. **所有 agent 回答同一个问题**：未来几秒车应该往哪里走、以多快的速度。
2. **接口唯一，路线自由**：CNN / LiDAR 融合 / BEV / VLM / candidate-selection / 规则规划，都只输出同一种 action。
3. **单位与坐标系写死，不做隐式换算**：平台侧只做一次 ego 变换（公式见第 2 节，已从源码验证）。
4. **观察与真值物理隔离**：observation 由宿主侧白名单构造；GT 永不进入下发通道。
5. **可重放**：同 seed + 同 action 序列 -> 逐点一致的状态序列。
6. **时效明确**：一个决策有明确的预算与过期语义，过期不能悄悄用旧决策装作新的。

---

## 2. 坐标系、单位、朝向（**这一节最容易出错，必须逐字实现**）

### 2.1 世界坐标系（模拟器内部）

- `x = 东`，`z = 南`（即 `-z = 北`）
- `heading = 0` 表示朝北，**顺时针为正**（北 -> 东 -> 南 -> 西）
- 单位：米、米/秒、秒；角度在内部用弧度，**下发给 agent 的字段一律带单位后缀**（`_m`、`_mps`、`_deg`）

> 依据：`src/jev-request.js` 中导航指令原文 `World coordinates x=east,z=south,heading 0=north`；`decisionInterval()` 使用 `state.speed_mps`。

### 2.2 Ego 坐标系（**Trajectory 的唯一合法坐标系**）

- `+right`：车身右侧为正
- `+ahead`：车头前方为正（`ahead < 0` 表示在车后）
- 原点：**后轴中心**（与 `planning.js` 的 `WHEELBASE = 2.7` 模型一致）

**世界 -> ego 变换**（`h` = 当前 heading，弧度）：

```js
const dx = p.x - ego.x;
const dz = p.z - ego.z;
const right =  dx * Math.cos(h) + dz * Math.sin(h);
const ahead =  dx * Math.sin(h) - dz * Math.cos(h);
```

**ego -> 世界使用同一个公式**（该 2x2 矩阵是自反的，`M * M = I`），这一点必须写成单测锁住：

```js
// 往返一致性测试：world -> ego -> world 必须回到原点（误差 < 1e-9）
```

> 依据：`src/jev-request.js` 中目的地向量的构造
> `state.nav.destination = [dx*cos(h) + dz*sin(h), dx*sin(h) - dz*cos(h)]`，
> 且同一文件的单位说明为 `points=[right,ahead], negative ahead=behind`。
> **采用与上游一致的 `[right, ahead]` 顺序与命名**，避免多一层字段映射（计划书写的 `x = lateral, y = forward` 在顺序上等价，但请统一改成 `right/ahead` 命名，减少歧义）。

### 2.3 点顺序

- Trajectory 的点**必须按 `ahead` 单调递增排列**（不能来回折返）
- 第一个点允许是 `[0, 0]`（当前位姿）
- 不允许出现 `NaN` / `Infinity`；非法点导致整条轨迹被拒收

---

## 3. Observation（平台 -> Agent）

每个决策 tick 下发一次。**这是唯一的下发通道，其实现必须集中在一个函数里**（建议 `src/platform/observation.js`），便于做白名单测试。

```jsonc
{
  "protocol_version": 1,
  "tick": 1204,                     // 决策序号
  "sim_time_s": 24.08,              // 仿真时间（不是墙钟）
  "ego": {
    "speed_mps": 12.4,              // 标量速度（暂不提供横摆角速度，见第 8 节）
    "accel_mps2": -0.4,
    "heading_deg": 87.2,            // 仅用于 debug 与朝向参考；ego 帧已消掉
    "steering": 0.08,               // 归一化 -1..1
    "footprint_m": [1.9, 4.6]       // [宽, 长]
  },
  "nav": {
    "command": "left",              // left | right | straight | merge | exit | arrive
    "distance_to_maneuver_m": 220.0,
    "remaining_m": 1840.0,
    "speed_limit_mps": 13.9,
    "destination_ego": [3.2, 41.0]  // [right, ahead]，ego 帧
  },
  "sensors": {
    "camera": {
      "front": { "width": 640, "height": 360, "fov_deg": 90, "format": "jpeg-q80" }
      // 图像数据走二进制通道，不放在 JSON 里
    },
    "lidar": {
      "points": 32768,              // 32 线 x 1024 方位
      "range_m": 80.0,
      "format": "uint16-range-quantized",
      "frame": "ego"               // 点云已经是 ego 帧
    }
  },
  "history": [                      // 自身历史状态，固定长度（默认 10 步 @ 10 Hz）
    { "dt_s": 0.1, "speed_mps": 12.1, "accel_mps2": -0.3, "steering": 0.05 }
  ]
}
```

### 3.1 白名单（Sensor Track 允许的字段）

`protocol_version`、`tick`、`sim_time_s`、`ego`（`speed_mps`/`accel_mps2`/`steering`/`footprint_m`）、`nav`、`sensors`、`history`。

### 3.2 黑名单（**任何 Track 下都不下发**）

`sim.perception`、`sim.sensorRange`、`sim.world`、`sim.traffic`（完整数组）、`sim.pedestrians`、`destination`（世界坐标）、`road boundary` 折线、信号灯内部状态、GT BEV、碰撞预测结果、候选轨迹与打分。

> 依据：上游 `src/simulation.js:1058-1089` 的 `scanScene()` 产出的 `perception` **是测距过滤后的真值**（精确位置、速度、信号灯颜色、行人是否在过街），无遮挡无噪声。它必须被排除在 Sensor Track 之外。
> 它**可以**作为 Planning Track 的输入（那正是上游 Jev 的输入形态），但要在 track 定义里显式声明。

---

## 4. Action（Agent -> 平台）

```jsonc
{
  "protocol_version": 1,
  "trajectory": [                    // 必需：ego 帧，米
    [0.0,  0.0],
    [0.1,  2.0],
    [0.3,  4.0],
    [0.8,  6.0],
    [1.4,  8.0]
  ],
  "speed_profile_mps": [12.4, 12.2, 11.9, 11.4, 10.8],   // 与 trajectory 等长（可选但强烈建议）
  "candidate_id": null,              // 可选：走 candidate-selection 路线时填
  "probabilities": null,             // 可选：{"v3": 0.68, "v1": 0.17, ...}
  "bev": null,                       // 可选：Model BEV（见第 6 节）
  "debug": { "reason": "keep lane" } // 可选：自由字段，UI 显示
}
```

### 4.1 ⚠️ 时间参数化问题（计划书没写，必须现在决定）

计划书给的示例轨迹是**等间距 2 米**的：

```
[[0,2],[0.1,4],[0.3,6],[0.8,8],[1.4,10]]
```

**等间距 = 没有时间信息 = 无法表达「刹车」「减速」「停车」。** 而自动驾驶最关键的恰恰是纵向速度。上游的候选是带速度的（`decisionOptions()` 产出的每个候选有 `velocity_mps`、`end_speed_mps`）。

**裁决建议（二选一，推荐 A）**：

- **A（推荐）时间参数化**：点按固定 `dt` 采样，默认 `dt = 0.2 s`，共 15 点覆盖 3 秒。点间距自动蕴含速度，控制器可以直接用纯跟踪 + 速度反解。**与上游 3 s / 20 Hz rollout 的时间尺度一致**（`VECTOR_HORIZON = 3`）。
- **B 空间参数化 + 显式速度**：点等间距（2 m），另给 `speed_profile_mps`。实现更直观，但需要控制器额外信任速度通道。

**无论选哪个，`protocol_version` 里必须写死 `dt` 或间距**，否则「同一条轨迹」在不同实现下含义不同。

### 4.2 平台对 action 的校验与拒绝语义

| 情况 | 平台行为 |
|---|---|
| `trajectory` 缺失 / 长度 < 2 | 拒收，本 tick 保持上一动作并标记 `stale`，计入 `invalid_actions` |
| 含 `NaN`/`Infinity` | 拒收，同上 |
| `ahead` 非单调递增 | 拒收（防止模型输出折返轨迹把控制器搞乱） |
| `|right| > 20 m` 或 `ahead > 100 m` | 截断到边界并警告（不拒收，避免课堂上一片红） |
| `speed_profile_mps` 与 `trajectory` 不等长 | 忽略速度通道 + 警告 |
| `candidate_id` 不在本 tick 的候选集合内 | 拒收并明确报错（**不允许回退到「随便选一个」**） |
| `probabilities` 和不为 1（容差 1e-3） | 归一化 + 警告 |
| `bev` 形状/通道不符 | 忽略 BEV，不影响驾驶（BEV 是可选输出） |

---

## 5. Python 侧接口（学生实际写的代码）

```python
from driving_arena import DrivingAgent   # 基类由 SDK 提供

class MyAgent(DrivingAgent):
    def reset(self):
        """每个 episode 开始时调用一次。清空所有内部状态。"""

    def act(self, observation):
        """
        observation: dict，字段见第 3 节（Python 侧是 dict / numpy 混合）
        返回: dict，字段见第 4 节
        """
        return {
            "trajectory": [[0.0, 0.0], [0.1, 2.0], [0.3, 4.0]],
            "speed_profile_mps": [8.0, 8.0, 7.5],
            "debug": {"reason": "keep lane"},
        }
```

### 5.1 Agent 必须满足的约束（会写进作业说明）

1. **纯函数式倾向**：不要在 `act()` 里做联网、读文件、读地图；需要状态就放 `self`。
2. **时间预算**：单次 `act()` 默认上限 **100 ms**（`docs/compute-budget.md` 定稿后写死）；超时按拒收处理并计数。
3. **不得访问真值**：进程内不挂载地图/GT 目录；评测时以只读沙箱运行。
4. **不得依赖墙钟**：所有决策只能用 `observation["sim_time_s"]` 与 `tick`，否则无法重放。
5. **确定性**：同一 `(seed, observation, self 状态)` -> 同一输出（随机性必须来自 `seed`）。

### 5.2 JS 侧适配（平台内部）

平台内部把 agent 抽象成同一个接口（Agent-agnostic Simulator 的核心）：

```js
class Agent {
  reset(seed) {}
  act(observation) { /* -> action */ }
}
```

`HumanAgent`（WASD 封装）、`RuleAgent`（复用 `decisionOptions()` 打分）、`JevAgent`（包住 `/api/decide`，**仅 Planning Track**）、`RemoteAgent`（WebSocket -> Python）都实现这个接口。

> ⚠️ **`HumanAgent` 之外的 JS agent 只能用于开发与基线，不能作为 Sensor Track 的提交物**，因为 JS 在页面内可以读到 `window.sim`（见 `01-review.md` R5）。Sensor Track 的提交物必须是 Python agent。

---

## 6. Model BEV 协议（可选输出）

```jsonc
{
  "bev": {
    "protocol_version": 1,
    "size_m": 80.0,          // 以 ego 后轴中心为中心，前后各 40 m
    "cell_m": 0.25,          // -> 320 x 320
    "orientation": "ego",    // 车头朝上（+ahead 对应图像上方）
    "channels": ["drivable", "lane", "vehicle", "pedestrian", "occupied", "unknown"],
    "dtype": "uint8",        // 0 = 否，1 = 是，255 = 未知/不适用
    "data": "npz:bev/<tick>.npz"   // 二进制通道，不放在 JSON 里
  }
}
```

- BEV 是**可选**输出：不输出时 UI 显示 `N/A`，不扣驾驶分（但 BEV Track 的分数为空）。
- `unknown` 通道是**一等公民**：模型可以表达「这里我不知道」，这与课程正文里「占据网络 / 物体恒存性」的教学点直接对应（`index.html:378`）。
- **GT BEV 只给 Planning Track 与教学分析**，Sensor Track 不得作为输入。

### 6.1 网格自由，评分统一（重要）

上面写的是**评分网格**，不是要求模型必须输出这个网格。模型可以自选量程 / 分辨率 / 朝向；平台评分时把它**重采样**到评分网格（`unknown` 位保留），重采样规则必须写死并单测。

理由：BEV 网格的选择本身是学员的设计决策（差异化来源之一，见 `07-bev-curriculum.md` 第六节）；同时评分又必须可比。

### 6.2 三域划分：可观测域才评分

平台按**传感器配置**逐帧计算可观测掩膜（相机用投影测试，LiDAR 用射线遮挡测试；实现见 `bev-poc/visible-domain.mjs` 与 `lidar-poc/`），BEV 指标只在对应域上计算：

| 域 | 定义 | 评分 |
|---|---|---|
| **A 永不可观测** | 超出量程 / 视场（车后、>80 m） | **不评分**；正确输出是 `unknown(255)` |
| **B 可观测** | 视场内且无遮挡 | **BEV-可见**：分通道 IoU / F1（主要指标） |
| **C 被遮挡** | 传感器看不到，但模拟器知道真值 | **BEV-推断**：物体恒存性（加分项） |

**实测依据**（`bev-poc/visible-domain.mjs`，可运行）：前视相机 640x360 / 水平 FOV 90 度 / 高 1.8 m / 俯仰 0 时——

| 协议 | 可观测比例 |
|---|---|
| 80 m x 80 m（前后各 40 m）@ 0.25 m | **23.4%**（后方 51200 格中 0 格可见） |
| 40 m x 40 m 前向 @ 0.5 m | **71.2%**（看不见：车头 2 m 内一圈 + 图像底部两角） |

**因此**：给相机路线评全网格 BEV 分数是无意义的（理论上限 23.4%），且会教模型学会瞎填。**默认 BEV 网格取「前向 40 m x 40 m @ 0.5 m」**；80 m x 80 m @ 0.25 m 只在 LiDAR / 融合路线推荐。

> 副作用（必须显式处理）：LiDAR 与相机的可观测域不同（前者 360 度 + 遮挡，后者前向锥体），所以 **BEV 分数天然是「按 Track 分别算域」的分数，不能跨 Track 直接比**。这与第 8 节的跨 Track 不合并排名一致。

---

## 7. 频率与时效

| 通道 | 频率 | 说明 |
|---|---|---|
| Sensor（camera / lidar） | 10-20 Hz | 相机默认 10 Hz（见 `01-review.md` R7 的体量估算） |
| Observation 下发 | 10 Hz | 图像与点云按各自频率刷新，JSON 每 tick 带最新一帧的引用 |
| Trajectory 上行 | 5-10 Hz | 默认 5 Hz（`dt = 0.2 s`，15 点 / 3 s） |
| VLM / 大模型决策 | 1-4 Hz | **必须配一个本地低频兜底**（保持上一轨迹 + 减速），不允许出现「等模型回答时车在加速」 |
| Controller（平台提供） | 30-60 Hz | 纯跟踪 + 速度反解，学生不写这一层 |

### 7.1 过期语义（对齐上游实践）

上游 `src/main.js` 的做法值得直接抄：`/api/decide` 用 `AbortSignal.timeout(12000)`，收到响应时若 `now - started > 1800 ms` 就**丢弃该决策**并重规划。平台应显式定义：

- `DECISION_BUDGET_MS = 1800`（默认，可配）
- 超过预算的 action -> 丢弃 + 标记 `expired` + 保持上一动作（并按上一动作的时效衰减速度）
- 连续 3 次失败 -> 该 episode 判定为 agent 故障（不是撞车），成绩单里分开记录

> 「agent 故障」与「驾驶失误」必须在成绩里分开，否则学生分不清是模型不行还是接口没接好。

---

## 8. Track 定义与允许输入矩阵

| Track | 允许输入 | 提交物 | 备注 |
|---|---|---|---|
| **Vision** | 前视 RGB + ego state + nav | Python agent | 最纯粹，第一场比赛用这个 |
| **Sensor Fusion** | RGB + LiDAR + ego state + nav | Python agent | |
| **VLM** | RGB + nav + 允许的状态；**决策 <= 4 Hz** | Python agent（本地或冻结 trace） | 不允许远端付费 API 进实时回路 |
| **Open** | 所有合法虚拟传感器（不含 GT） | Python agent | |
| **Planning** | GT 结构化感知（`perception`、路网、信号灯、候选打分） | JS 或 Python | **原版 Jev 属于这一组**；不与 Vision 组混排 |

**公平性硬规则**：

- 跨 Track 的成绩**不合并排名**（计划书已明确，这里写成硬约束）；
- 「允许输入」由评测 runner 强制执行（进程沙箱 + observation 白名单），不是靠自觉；
- 每个 Track 的提交必须带 `manifest.json`（算力声明见第 9 节）。

---

## 9. 版本、冻结与提交物

### 9.1 需要版本化的东西（缺一个就无法公平复赛）

| 对象 | 字段 | 冻结方式 |
|---|---|---|
| 协议 | `protocol_version` | 本文档 |
| 数据集 | `dataset_version` + 每 episode 的 `meta.json` | 哈希 + 发布目录 |
| 地图/世界 | `world_type` + `seed` + `map_version` | seed 即复现；地图生成代码 pin commit |
| 传感器配置 | `sensor_config_hash`（分辨率/FOV/线数/量程） | 写进 observation 与 manifest |
| 评测协议 | `eval_protocol_version`（tick 频率、超时、算力上限、指标定义） | 写进成绩单 |
| Agent | `manifest.json`：权重哈希、依赖版本、参数量、训练时长、每 tick 耗时 | 提交时校验 |

### 9.2 提交物形态（对应课程正文「提交到统一评测服务器」）

```
submission/
  manifest.json      # protocol_version / dataset_version / 算力声明 / 依赖
  model/             # 权重（或 ONNX）
  agent.py           # 实现 DrivingAgent，仅此一个入口
  requirements.txt   # 仅允许 SDK 白名单内的依赖
```

评测 runner 负责：装沙箱 -> 加载权重 -> 按 `eval_protocol_version` 跑 N 个隐藏 seed -> 输出成绩 JSON（含每次决策耗时）。

---

## 10. 待裁决清单（Phase 1 冻结前必须逐条拍板）

| # | 问题 | 建议 | 影响 |
|---|---|---|---|
| 1 | Trajectory 用时间参数化还是空间参数化？ | **时间参数化**（`dt = 0.2 s`，15 点 / 3 s） | 决定控制器能否表达刹车 |
| 2 | 是否提供 `accel_mps2` 与横摆角速度？ | 提供 `accel_mps2`；横摆角速度 Phase 1 暂不提供 | 决定模型能做什么动力学推理 |
| 3 | 单次 `act()` 时间预算 | 100 ms（写进 `docs/compute-budget.md`） | 公平性核心 |
| 4 | 是否允许 agent 保留跨 tick 状态 | 允许（`self`），但必须能在 `reset()` 清空 | 影响 VLM/记忆型模型 |
| 5 | 相机 FOV 默认值 | **90 度**（计划书建议）；注意上游主相机是 52 度，sensor camera 是新相机 | 影响视野与训练分布 |
| 6 | LiDAR 是否进第一版 | 进，但按 `02-task-breakdown.md` 第 12 节的顺序可整段砍 | 决定 Vision-only 能否先跑通 |
| 7 | BEV 作为输入是否允许（Planning Track 除外） | **不允许**（GT BEV 不入 Sensor Track） | 反泄漏 |
| 9 | 默认 BEV 网格 | **前向 40 m x 40 m @ 0.5 m**（可见域 71.2%） | 决定相机路线的 BEV 分数是否有意义 |
| 10 | 域 C（被遮挡）是否计入总分 | 计入，但**单独一列**「BEV-推断」，不混进 BEV-可见 | 让物体恒存性可量化，同时不污染感知指标 |
| 11 | 三域掩膜由谁算 | **平台算**（学员不可改），且随 episode 存档 | 可复算、可审计 |
| 8 | `candidate_id` 是否暴露候选的完整打分 | 只暴露 id 与语义名（复用 `candidateName()`），不暴露内部打分 | 防止「读打分抄答案」 |

---

## 11. 这份规范怎么被验证

接口规范不是文档，是**可执行断言**。冻结时必须同时交付：

```
tests/protocol.test.js        # 字段白名单、ego 变换自反性、action 校验与拒绝语义
tests/no-leak.test.js         # 相机层 / LiDAR 层 / observation 黑名单
npm run replay:check          # 同 seed + 同 action -> 逐点一致
python -m driving_arena.selftest   # Python 侧 schema 校验与往返测试
```

**任何一条不过，接口就不算冻结。**