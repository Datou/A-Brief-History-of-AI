# 09 — 按 FSD / ADS 的做法修正我们的 BEV 设计

你的批评是对的：之前的 BEV 协议（80m×80m @ 0.25m、6 通道平面网格）是我推出来的，不是从工业方案里学来的。这一份先查工业界实际怎么做，再改我们的设计。

---

## 2026-09 落地裁决：地图先验 + 实时感知，不做“道路掩膜裁目标”

“商用 BEV 是纯视觉还是结合地图”没有单一答案，必须把**传感器路线**和**BEV/HMI 的信息来源**分开：

- Waymo 官方说明其 Driver 用高精自建地图与实时传感器数据匹配定位，感知侧同时使用 LiDAR、相机等传感器；地图包含车道线、路缘、斑马线和标志。这是典型的“地图静态先验 + 多传感器动态感知”。来源：[Waymo Driver](https://waymo.com/waymo-driver/)、[Waymo Open Dataset](https://waymo.com/open/about/)。
- Apollo 官方架构把 HD Map / Localization 与 Perception 分成独立组件，感知侧明确是 LiDAR、相机、雷达融合。来源：[Apollo Open Platform](https://developer.apollo.auto/)。
- Tesla 的 camera-only / Tesla Vision 说的是**感知传感器路线**，不能据此推出“导航地图和道路拓扑也完全不用”。它是行业中的另一条路线，不应被拿来代表所有量产方案。

因此当前仿真按更通用的量产分层实现：

1. **地图层**只提供道路中心线、宽度、连接路/匝道等静态先验；道路外以低对比度颗粒迷雾显示。
2. **感知层**提供 free / unknown、车辆、摩托、行人、交通灯和未知占据；unknown 只是薄雾，不盖掉地图道路边界。
3. **动态目标层优先级最高**：车辆/行人等目标无论在道路内外都进入检测、跟踪与白模渲染。地图只能解释“通常哪里是路”，绝不能把越界车辆、逆行目标或冲入路外的行人裁掉。
4. **地图缺失时不猜**：道路判定返回 unknown，仍保留全部感知目标；规划侧应降级依赖实时可行驶空间/占据，而不是把“无地图”当“非道路”。

实现位置：`_audit/jev/src/sensor-panels.js` 的 `roadMap` / `isMappedDrivableEgo` / `drawBev3D`。运行时统计 `stats().sem.det.offRoad` 可核对道路外目标是否仍被识别，`mapAvailable` / `mapSegments` 可核对地图先验是否存在。

---

## 一、工业界的实际做法（带来源）

### 1. Tesla Occupancy Network（AI Day 2022）

来源：技术笔记 [Autopilot-Updating-Notes / 8.1.2 环境感知算法](https://github.com/animebing/Autopilot-Updating-Notes/blob/main/ch08_%E5%8E%82%E5%95%86%E6%96%B9%E6%A1%88/8.1%20%E7%89%B9%E6%96%AF%E6%8B%89%20AI%20Day2022/8.1.2%20%E7%8E%AF%E5%A2%83%E6%84%9F%E7%9F%A5%E7%AE%97%E6%B3%95.md)

七个步骤：**Image Input**（8 个摄像头，标定后直接输入，**不使用 ISP**——取传感器原始 4 位颜色、16 倍动态范围直入网络以降低延迟）→ **Image Featurizers**（RegNet + BiFPN）→ **Spatial Attention**（多相机 query + 空间 query）→ **Temporal Alignment**（自车轨迹对齐 + 特征对齐）→ **Deconvolutions** → **Volume Outputs**（体积占用，含 NeRF 式状态以表达复杂遮挡）→ **Queryable Outputs**（查询修正位置与尺寸）。

关键事实：
- **约 10 ms 完成建模**，已跑在所有 FSD 车上
- 由**自动标注**算法训练
- 原文的动机表述：**「与 BEV 相比，Occupancy Networks 让自动驾驶对可行驶空间有了进一步的理解，对后续决策更加友好」**

**新车道算法的三个组件**（同来源）：
1. 视觉组件：8 路视频 → 卷积/注意力编码 → 带粗略路线的稠密张量
2. 地图组件：**车道引导**（不是高精地图），提供交叉口提示、车道内拓扑、路口车道数等属性
3. **语言组件**：把这个稠密张量当作"图像转字幕"任务，输出**车道语言**——用词与符号编码 3D 车道位置，用修饰语编码连通关系

> 这条对我们直接有用：**Tesla 表达车道拓扑用的是 token 序列 + 连通修饰，而不是栅格通道。** 这正好对应我们要冻结的 `candidate_id` / route 接口。

### 2. Occ3D（NeurIPS 2023）——占据预测的评测基准

来源：[arXiv:2304.14365](https://arxiv.org/abs/2304.14365)（摘要）

- 提出 **dense, visibility-aware labels** 的生成流水线：**voxel densification + occlusion reasoning + image-guided voxel refinement**
- 提供 Occ3D-Waymo 与 Occ3D-nuScenes 两个基准
- 动机原文：现有方法聚焦 3D 检测框，"neglecting finer geometric details and **struggling to handle general, out-of-vocabulary objects**"

>**这一条直接印证了我们之前的设计**：我在 `07-bev-curriculum.md` 里提的"三域划分（可观测 / 被遮挡 / 不可观测）+ 只在可观测域评分"，在工业界就是 **visibility-aware labels**。它不是我的发明，是标准做法。差别只是：我用"相机视场 + 建筑遮挡"近似，Occ3D 用"体素加密 + 遮挡推理 + 图像引导精修"三步。

### 3. 华为 ADS：GOD 网络

来源为中文车媒（[汽车之家：都在比智驾，华为 ADS 3.0 厉害在哪](https://chejiahao.autohome.com.cn/info/16192965)、[智能车俱乐部](https://www.smartautoclub.com/p/39507/)），**属于二级来源，不是论文**，我按这个可信度引用：ADS 的 **GOD（General Obstacle Detection，通用障碍物检测）** 的核心主张是**摆脱白名单**——不依赖预设的物体类别清单，直接检出异形/未知障碍物，配合 PDP 预测决策规划网络。

这与 Occ3D 摘要里说的"3D 检测框处理不了 out-of-vocabulary 物体"是**同一个技术判断**：从"检测已知类别"转向"建模占据与几何"。

---

## 二、由此对我们的设计做的五处修正

| # | 原来 | 改成 | 依据 |
|---|---|---|---|
| 1 | **平面 BEV**（2D 网格，0.25m/格） | **三维占用体积**（体素） | Tesla 明确说占用比 BEV 对可行驶空间理解更深；Occ3D 也是体积 |
| 2 | 6 通道（drivable/lane/vehicle/pedestrian/occupied/unknown） | **occupied / free / unknown 三态** + 语义子类，**评分只算被观测到的体素** | Occ3D 的 visibility-aware labels |
| 3 | 车道用栅格通道表达 | 车道用 **token + 连通修饰**表达，栅格只作可视化 | Tesla 车道语言组件 |
| 4 | 采到的相机图可以加叠加层/后处理 | **不做任何美化**，原始图像直入模型 | Tesla 连 ISP 都跳过（降延迟）——与 `05-sensor-policy.md` 的结论一致 |
| 5 | 未定算力预算 | 参照：Tesla 约 **10 ms** 完成一次完整占用建模 | 用来校准我们的"每 tick 预算"是否离谱 |

---

## 三、本次渲染的实测数字

`bev-poc/render-occ.mjs`（可运行）在真实仿真状态上生成占用体素：

**规格**（我们对齐工业量级的选择，**不是引用 Occ3D 的确切参数**——见第五节）
`0.4 m` 体素 × `200 × 200 × 16` 层 × `±40 m`，高度 clamp 到 `5.4 m`，共 **640,000 体素**。

| 三态（Occ3D 语义） | 体素数 | 占比 |
|---|---:|---:|
| occupied | 269,471 | 42.1% |
| free | 81,946 | 12.8% |
| **unknown（未被观测）** | **288,583** | **45.1%** |

| 类别 | 体素数 | 占已占据体素 |
|---|---:|---:|
| BUILDING | 182,608 | **67.8%** |
| SIDEWALK | 52,077 | 19.3% |
| ROAD | 32,916 | 12.2% |
| VEHICLE | 1,314 | **0.5%** |
| TREE | 528 | 0.2% |
| PEDESTRIAN | 28 | **0.01%** |

**三个必须写进评分规范的结论**：

1. **unknown 占 45.1%** —— 不做 visibility mask 就意味着近一半的体素在评分时是"要求模型猜"。这正是 Occ3D 要做 visibility-aware 标签的原因。
2. **类别极度不平衡**：建筑 67.8% vs 车 0.5%、行人 0.01%（相差三个数量级）。**只看 mIoU 会被 stuff 类完全主导**（这正是 nuScenes mIoU 被诟病的地方）。我们必须：分类别报告 + 安全加权（近处/行人/与轨迹相交的体素权重更高）。
3. **渲染耗时**：640k 体素填充 136 ms + 可见性推断 57 ms（Node，单线程）；三维视图画出 1891 根柱子（其中动态物体 42 根）。

---

## 四、渲染出来的四张图

| 图 | 内容 |
|---|---|
| `occ-p3d.png` | **等轴测三维占用**（每 1m 一柱，颜色=该柱最高类别）。静态（建筑/树）调暗、动态（车/人）全亮画在最上层——工业 HMI 的做法，否则 67.8% 的建筑会把 0.5% 的车淹没 |
| `occ-height.png` | **BEV 高度图**：每格最高占据高度（0-5.4m）。垂直结构（建筑/树）从平坦路面里跳出来 |
| `occ-states.png` | **Occ3D 式三态标签**：occupied / free / unknown |
| `occ-slice.png` | **0-2m 语义切片**：传统 BEV 检测器的视角（对比用，说明"平面 BEV 丢掉了什么"） |

---

## 五、坦白两件事

1. **Occ3D 的确切网格参数我没能核实**：我想从它的 GitHub README 确认（`Tsinghua-MARS-Lab/Occ3D` 路径返回 404），所以 `0.4m × 16 层 × ±40m` 是**我们对齐工业量级的选择**，不是引用。要写进课程材料的话，需要先核实原文（`arxiv.org/html/2304.14365v3`）。
2. **我看不见图**（模型无图像输入），验证全靠像素统计：三维面板 13.1% 非背景像素、1891 根柱子（42 根动态）、高度图与切片各 8-11 种颜色。图是给你看的——**如果哪张图看着不对，你说，我按你的描述改**。

---

## 六、还没做完、但被工业方案指出来的两件事

1. **时间对齐（Tesla 的第 4 步 Temporal Alignment）**：我们目前完全没有做时序。Tesla 明确把"自车轨迹对齐 + 特征对齐"作为独立一步，这对应我们该做的 F1 标定/时序实验（±50ms 偏移看鬼影）。
2. **车道 token 化**：Tesla 的车道语言组件说明"拓扑用语言表达"比"用栅格表达"更有优势。我们的 `candidate_id` 接口已经走在这条路上，可以进一步做成"车道 token + 连通修饰"的显式表示，而不是 6 通道里的一个 `lane` 位。
