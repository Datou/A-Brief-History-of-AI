# 从 geometry640 走向实时可变角度推理

## 先纠正架构

geometry640 已经完成了以下工作：

- 车辆轮廓和未观测车身补全
- 建筑墙体和屋顶补全
- 多相机实测纹理映射
- 深度、owner 和遮挡处理
- 对任意 yaw 的 640×360 视角渲染

因此，实时网络不应该再把 geometry640 降级成一个只输出粗糙 RGB 的模块。正确目标是把 geometry640 的**场景重建状态**蒸馏给一个快速网络。

## 最终数据流

```text
六路 RGB + LiDAR + CAN + 标定
              ↓
    实时场景学生网络 SceneStudent
              ↓
       当前时刻的可查询场景状态 S_t
              ↓
  传入用户要求的相机位姿和内参
              ↓
    geometry640 风格 GPU 光栅器
              ↓
        640×360 RGB / depth / owner
```

Painter 不在第一版实时主链路中。只要 SceneStudent 达到 geometry640 的车身、建筑和纹理质量，就直接从场景状态渲染最终画面。

## 为什么不能直接训练成一张 2D 图

当前的 `train_geometry_student.py` 是一个 2D 诊断模型。它输入 yaw，直接预测一个固定分辨率的 RGB/depth/owner 图。这样做有三个问题：

1. 换 yaw 就要重新猜一张图，网络没有一个可重复查询的三维场景状态。
2. 训练标签只覆盖有限的 yaw，容易在未见角度上崩溃。
3. 车辆、建筑和纹理之间的遮挡关系没有保存在一个可渲染的表示中。

这个模型可以保留作基线，不能作为最终实时几何网络。

## geometry640 教师应该导出什么

每个当前时刻运行一次 geometry640，生成一个不依赖查询相机的教师场景包 `teacher_scene`。建议包含：

```text
static_surface
  road plane / road patches
  building wall envelopes
  fitted roof primitives
  poles and other static objects

dynamic_slots
  object class
  world pose and velocity
  length / width / height
  fitted body shape parameters
  glass / wheel / lamp parameters
  object texture atlas or texture latent

appearance
  multi-camera texture atlas
  far/background appearance
  per-element confidence

calibration
  ego pose, camera intrinsics, camera extrinsics
```

现有 geometry640 代码已经有这些信息的来源。`geometry640_vehicles.py` 产生车体参数，`geometry640_roofs.py` 产生屋顶参数，`geometry640_texture.py` 产生多相机纹理，`geometry640_render.py` 已保存 `geometry.json`、depth 和 owner。下一步是把这些中间结果统一序列化成一个可直接渲染的 `teacher_scene.npz/json`，而不是只保存最终 PNG。

## 学生网络应该预测什么

SceneStudent 的输出应该是场景状态，而不是某个 yaw 的最终图像：

```text
BEV / world-aligned static feature grid
N 个动态 object slots
每个 slot 的类别、位姿、尺寸、速度、形状码、纹理码
建筑 envelope 和 roof code
道路平面和静态表面特征
每个元素的 confidence
```

网络输入仍然只有：

```text
当前和过去允许使用的 RGB、LiDAR、CAN、标定
```

用户请求的 yaw、pitch、距离和相机内参不应改变 SceneStudent 的场景编码。它们只在最后的 rasterizer 查询时使用。这样同一个 `S_t` 可以一次生成任意多个角度。

## 训练方式

### 第一步，建立离线教师包

对每个 train clip/frame：

1. 用当前可用的 RGB、LiDAR、CAN 和历史窗口运行 geometry640。
2. 保存完整的车、建筑、路面、纹理和 confidence 参数。
3. 用同一个教师场景随机渲染多个相机位姿，例如 yaw `-120° 到 120°`，每 10° 或 15° 取一个点，同时随机改变 pitch、距离和焦距。

### 第二步，训练 SceneStudent

学生从传感器输入预测 `S_t`，使用以下损失：

- object slot 的类别、位姿、尺寸和速度损失
- 车身和屋顶参数损失
- 纹理 atlas 或纹理 latent 损失
- 多相机 RGB 渲染损失
- depth 损失
- owner 分类损失
- 轮廓 IoU 损失
- 在世界坐标中的时间一致性损失
- confidence 校准损失

多视角渲染损失很重要。只用一张 yaw=0 的教师图，学生学不会可变角度。学生每次预测一个场景状态，然后从同一个状态渲染多个随机角度，必须同时匹配这些教师画面。

### 第三步，拆分训练和验收

- train、validation、test 按录像片段拆分，不能只随机拆帧。
- 测试角度必须包含训练中没有出现的 yaw。
- geometry640 作为教师指标，仿真真值作为独立验收指标。
- 继续使用现有 90% 随机视角门禁，同时增加未见 yaw 门禁。

## 实时推理结构

```text
每个传感器时刻：
  SceneStudent(RGB, LiDAR, CAN) → S_t

用户拖动视角时：
  Rasterizer(S_t, camera_pose, intrinsics) → 640×360
```

场景网络只运行一次。用户每改变一次 yaw，只重新执行 GPU 光栅化，不重新跑车身拟合、建筑补全或纹理融合。这是从离线 geometry640 变成实时可变角度的关键。

## Painter 的位置

Painter 不是这条路线的基础依赖。第一阶段应该先达到：

```text
SceneStudent + geometry640 rasterizer ≈ geometry640
```

只有在以下情况出现时才加 Painter：

- 学生场景的高置信几何已经正确，但纹理仍然有小孔洞
- 完全不可观测表面需要更强的外观先验
- 需要生成未来帧，而不是只渲染当前时刻

届时 Painter 应接收 `student_scene_render + depth + owner + confidence`，只修补低 confidence 或未观测区域。它不应再接收旧的 frozen Reconstructor `coarse`。

## 需要废弃的过渡做法

以下做法不能作为最终架构：

```text
SceneStudent → 直接预测某一个 2D yaw 图 → 塞进旧 coarse 接口 → Painter
```

它只验证了网络可以拟合部分 geometry640 图像，没有验证实时可查询的三维场景能力。

## 推荐实施顺序

1. 从现有 geometry640 代码导出完整 `teacher_scene`。
2. 抽出一个与 yaw 无关的 `render_scene(scene, camera)` 接口。
3. 用同一场景的多 yaw、多 pitch、多距离渲染结果训练 SceneStudent。
4. 先做当前时刻的实时可变角度渲染，不接 Painter。
5. 在未见片段和未见角度上通过 90% 门禁。
6. 再决定是否需要低置信区域 Painter。

## 结论

geometry640 的正确继承关系是：

```text
geometry640 离线重建器
       ↓ 蒸馏完整场景状态
SceneStudent 实时场景预测器
       ↓ 查询任意相机位姿
geometry640 风格实时光栅器
       ↓
640×360 可变角度画面
```

核心不是让学生网络先生成一张粗图，而是让它学会一次性生成一个**可以被任意相机重复查询的完整场景**。
