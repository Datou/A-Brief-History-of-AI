# geometry640 完整 teacher_scene → SceneStudent v2 盲测报告

## 已完成

### 1. 完整 teacher_scene

输出目录：`D:/brilliant/out/check/scene-v2/teacher_scene`

共 40 个场景包，包含：

- 车辆参数和补全车身
- 建筑墙体和屋顶参数
- 路面 RGB 地图
- 路面观测支持图
- 车道线候选图
- 六路相机的静态纹理点
- 车辆实测纹理 atlas
- 杆件和远景环带纹理
- 多个 yaw 的 geometry640 教师图、depth、owner

teacher_scene 回放检查：27 个旧有开发视角全部通过，RGB 最大差 1 个灰度级，owner mismatch 为 0，说明场景包可以脱离原始 geometry640 过程重放。

### 2. SceneStudent v2

学生网络从六路 RGB、LiDAR 和 CAN 预测：

- 车辆形状和位姿修正
- 屋顶参数
- 路面纹理残差
- 车道线置信图

不读取教师包、仿真物体标签或目标角度。学生场景只建立一次，随后通过 GPU rasterizer 查询不同相机角度。

模型：`D:/brilliant/out/check/scene-v2/scene_student.pt`

### 3. 完整渲染层

已经补入：

- 路面纹理
- 路面观测纹理
- 车道线保留和候选增强
- 车辆实测纹理 atlas
- 建筑墙体和屋顶
- 路灯、树木和远景环带

Painter 没有接入。

## 未见场景、未见角度盲测

盲测录像：

- `blind-294301-city`
- `blind-294302-town`
- `blind-294303-city`

这些 seed 没有出现在训练和验证集。训练角度为 `-45°、0°、120°`，盲测角度为 `-32°、12°、37°`。

共 27 个机位，全部通过自车遮挡检查并进入评分。

平均结果：

| 输出 | RGB L1 | 路面 RGB L1 | 车辆 IoU | Depth 命中 | 建筑 Depth 命中 |
|---|---:|---:|---:|---:|---:|
| SceneStudent v2 | 0.0698 | 0.0432 | 0.7686 | 0.6606 | 0.5181 |
| geometry640 | 0.0649 | 0.0409 | 0.7619 | 0.6681 | 0.5693 |

SceneStudent 与 geometry640 的平均 RGB L1 差为 `0.01696`。

## 640×360 三行对比

示例为 `blind-294302-town`、第 34 帧、未见 `+37°` 角度：

![SceneStudent、geometry640、真值](D:/brilliant/out/check/scene-v2/review/blind-294302-town-f34-yaw37.png)

完整交互浏览：

[打开 27 组盲测对比](D:/brilliant/out/check/scene-v2/index.html)

每组都包含 SceneStudent、geometry640、仿真真值和滑动对照。

## 实时性

测试 GPU 为 RTX 4090。

- 学生场景建立：约 2.1–4.0 秒，当前实现包含 CPU 传感器处理、目标聚类和纹理 atlas 构建
- 场景上传和 GPU baking：约 0.37–0.53 秒
- 场景状态建立后，任意新角度渲染 p50 约 1.98 ms，p95 约 4.01 ms，最大约 5.52 ms
- 同一场景切换角度不重新运行 SceneStudent

目前的实时优化重点是把 CPU 场景建立改成 CUDA 检测、GPU texture atlas 和增量更新。角度切换本身已经是实时的。

## 门禁结论

当前 SceneStudent v2 **还没有通过原来的 90% 统一重建门禁**。学生门禁为 5/27 个视角通过，geometry640 教师为 11/27 个通过。主要原因是该门禁的建筑高处 depth 和 RGB 阈值是为较容易的 hold 集设定的，盲测中的建筑远景和侧视角更难，甚至 geometry640 教师本身也没有达到 90%。这不能被写成学生已经达到 90%。

当前正确结论是：

- 场景包能够无损重放 geometry640
- 车道线和实测路面纹理已经进入完整主链路
- 学生已经能在未见录像和未见角度生成可查询画面
- 学生与教师接近，但还没有达到替代 geometry640 的质量门槛
- 暂时不接 Painter，先继续提升 SceneStudent 的建筑高处和侧视纹理

## 复现命令

```powershell
$py='C:\Users\doggi\AppData\Local\Programs\Python\Python312\python.exe'
Set-Location D:/brilliant/capstone/reality-view

# 导出 teacher_scene
& $py -B evaluation/scene_packet.py --parts 3 --part 0
& $py -B evaluation/scene_packet.py --parts 3 --part 1
& $py -B evaluation/scene_packet.py --parts 3 --part 2

# 生成教师/学生特征并训练
& $py -B evaluation/scene_features.py
& $py -B evaluation/scene_train.py

# 盲测和真值对比
& $py -B evaluation/scene_blind.py
& $py -B evaluation/scene_reference.py
& $py -B evaluation/scene_score.py
```
