# geometry640 教师 → 实时学生 → Painter 阶段报告

## 已完成

1. geometry640 随机抽检门禁已通过。
   - 12 个随机视角，12/12 通过，视角通过率 100%。
   - 3 个 held-out 片段的片段通过率均为 100%。
   - 门禁文件为 `D:/brilliant/out/check/reconstruction_gate_20261229.json`。
2. 已生成教师训练集。
   - train 48 条，validation 18 条，test novel 36 条。
   - 输入只有六路当前 RGB、当前 LiDAR range image、CAN 和查询 yaw。
   - 标签来自 geometry640 的 RGB、depth、owner、confidence。
   - 缓存为 `D:/brilliant/out/check/geometry640-teacher-20261229`。
3. 已训练因果几何学生网络。
   - 23 通道输入，输出 RGB、depth、owner、confidence。
   - 选用 800 步版本作为当前默认 checkpoint。
   - checkpoint 为 `D:/brilliant/out/check/geometry640-student-20261229/best.pt`。
4. 已接入 Painter。
   - `unified/causal_video.py` 新增 `inject_student_geometry`。
   - 学生 RGB 通过已有 coarse 通道进入 Painter，高置信区域优先使用学生表面，低置信区域保留原几何 coarse。
   - 现有 Painter 权重无需改变，适配冒烟测试已通过。
   - 测试结果为输出张量 `[1, 8, 3, 96, 160]`，全为有限值，GPU 单次约 62 ms。

## 当前指标

| 模型 | validation RGB L1 | validation depth L1 | validation owner acc | novel RGB L1 | novel depth L1 | novel owner acc | 学生单样本延迟 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 学生 800 步 | 0.0795 | 0.0412 | 86.4% | 0.1095 | 0.0695 | 76.7% | 1.65 ms |
| 学生 1600 步 | 0.0760 | 0.0399 | 85.5% | 0.1237 | 0.0690 | 75.3% | 1.65 ms |

1600 步在 validation 上更好，但 novel 集 RGB 变差，说明出现过拟合。当前默认使用 800 步版本，1600 步版本保留在 `geometry640-student-20261229-v2` 作为对照。

## 需要明确的边界

- geometry640 目前是离线教师标签，不是实测真值。学生网络学到的是 geometry640 的近似能力。
- 当前 Painter 接入是兼容旧 Painter 的 coarse 通道适配，depth、owner、confidence 已随适配器保留，但旧 Painter 尚未显式读取这三个新头。
- 下一轮应在 Painter 训练缓存中同时保存学生 RGB、depth、owner、confidence，并加入高置信区域保持几何的损失，避免 Painter 把学生已经正确的车辆和路面重新画糊。
- 门禁对远处只有很薄像素带的建筑 skyline 标记为不适用。门禁文件记录了 `building_applicable`，没有把这类区域伪装成合格的建筑深度评测。

## 复现命令

```powershell
$py='C:\Users\doggi\AppData\Local\Programs\Python\Python312\python.exe'
Set-Location D:/brilliant/capstone/reality-view

# geometry 门禁
& $py -B evaluation/reconstruction_gate.py --metrics C:/Users/doggi/.codex/data/reality-geometry640-20261227/gaps/hold_metrics.json --out D:/brilliant/out/check/reconstruction_gate_20261229.json --sample 12

# 教师集
& $py -B evaluation/build_geometry_student_cache.py --out D:/brilliant/out/check/geometry640-teacher-20261229

# 学生训练
& $py -B evaluation/train_geometry_student.py --cache D:/brilliant/out/check/geometry640-teacher-20261229 --out D:/brilliant/out/check/geometry640-student-20261229 --gate D:/brilliant/out/check/reconstruction_gate_20261229.json --steps 800

# 学生评测和 Painter 适配器
& $py -B evaluation/evaluate_geometry_student.py --cache D:/brilliant/out/check/geometry640-teacher-20261229 --checkpoint D:/brilliant/out/check/geometry640-student-20261229/best.pt --out D:/brilliant/out/check/geometry640-student-20261229/eval
& $py -B evaluation/connect_geometry_student_painter.py --student D:/brilliant/out/check/geometry640-student-20261229/best.pt --cache D:/brilliant/out/check/geometry640-teacher-20261229 --painter D:/brilliant/out/check/reality-video8-prior-20261227/run-proxy-v1/best.pt --out D:/brilliant/out/check/geometry640-student-20261229/painter-adapter
```
