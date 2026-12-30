# geometry640 teacher_scene 和 SceneStudent 阶段报告

## 已完成

### teacher_scene 导出

导出目录为 `D:/brilliant/out/check/geometry640-teacher-scene-20261229`。

当前包含 9 个 geometry640 detail 锚点：

- `tr-10206-town` 4 个时刻
- `tr-10207-city` 4 个时刻
- `tr-queue-10300-city` 1 个时刻

每个场景包含：

- 车辆的世界位姿、尺寸、车身形状、玻璃和主色
- 建筑范围、墙面颜色和屋顶参数
- 多相机纹理采样得到的静态点和车辆纹理点
- `-45°`、`0°`、`120°` 三个完整 geometry640 渲染结果
- depth、owner、纹理权重和镜像纹理权重

示例场景为 `tr-10207-city-f076.json` 和同名 `.npz`。该场景包含 4 个车辆、1 个屋顶、5 个建筑、332085 个静态纹理点和 37325 个车辆纹理点。

### SceneStudent 训练

SceneStudent 输入仍然只有六路 RGB、LiDAR 和 CAN。它输出 588 维场景状态，包括：

- 12 个车辆 slot
- 12 个屋顶 slot
- 12 个建筑 slot

训练缓存为 `D:/brilliant/out/check/geometry640-scene-student-20261229`。

当前按录像片段划分：

- train 4 个 town 场景
- validation 4 个 city 场景
- test 1 个 queue 场景

模型为 `D:/brilliant/out/check/geometry640-scene-student-20261229/run/best.pt`。

validation 最佳状态向量 L1 为 `0.0802`，场景元素存在性准确率约 `90.2%`。这是小规模流程验证结果，不能作为最终泛化成绩。

### 任意角度渲染

`render_scene_student.py` 已经接入 SceneStudent 输出，单次场景编码约 `0.86 ms`，随后可以查询 `-60°、-30°、0°、30°、60°` 等角度。

预览图为 `D:/brilliant/out/check/geometry640-scene-student-20261229/render/student_arbitrary_yaw.png`。

## 当前限制

这一步已经实现了“场景状态 → 任意角度查询”的结构验证，渲染器当前使用快速道路和天空底图，并绘制学生预测的车辆、建筑和屋顶。静态点云和纹理 atlas 已经写入 teacher_scene，下一步需要把它们接入 GPU rasterizer，才能恢复 geometry640 的完整路面、墙面和实测纹理质量。

当前训练样本只有 9 个锚点，规模不足以验收真实泛化。下一轮需要从更多独立录像片段导出 teacher_scene，再重新训练和执行 90% 未见片段、未见角度门禁。

Painter 没有接入。

## 复现

```powershell
$py='C:\Users\doggi\AppData\Local\Programs\Python\Python312\python.exe'
Set-Location D:/brilliant/capstone/reality-view

& $py -B evaluation/export_geometry640_teacher_scene.py --out D:/brilliant/out/check/geometry640-teacher-scene-20261229
& $py -B evaluation/build_scene_student_cache.py --out D:/brilliant/out/check/geometry640-scene-student-20261229
& $py -B evaluation/train_scene_student.py --cache D:/brilliant/out/check/geometry640-scene-student-20261229 --out D:/brilliant/out/check/geometry640-scene-student-20261229/run --steps 1200
& $py -B evaluation/render_scene_student.py --cache D:/brilliant/out/check/geometry640-scene-student-20261229 --checkpoint D:/brilliant/out/check/geometry640-scene-student-20261229/run/best.pt --out D:/brilliant/out/check/geometry640-scene-student-20261229/render --split test
```
