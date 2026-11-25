# Reality View 复刻（6 路环视 + 128 线激光雷达 → 可拖动视角的生成式画面）

目标：只用车上传感器，训练一个扩散模型重建道路场景，允许拖动改视角（对应 FSD V15 的 Reality View）。
**训练与评测只用真实车队能拿到的信号**：仿真只扮演"世界 + 传感器"，不用它渲染任意视角真值。

## 流水线

| 阶段 | 代码 | 产物（都在 `E:/reality-data/clips-v1/<片段>/`） |
|---|---|---|
| ① 片段日志 | 仿真 `src/capture-reality.js` + `bev-poc/{run-reality,recv-clip,capture-reality-all}.mjs` | `index.json`（标定、CAN）、`ranges.bin`、`images/` |
| ② 离线自动标注 | `autolabel/run.py`（位姿 = CAN + ICP；检测 = `bev-v5.pt` + 点云聚类；跟踪 + 离线平滑 + 占据持续性） | `autolabel.json` |
| ③ GS 教师 | `teacher/batch.py` → `fit.py` + `render.py`（gsplat） | `teacher/gaussians.pt`、`teacher/orbit/`（轨道视角 + 置信度图） |
| ④ 学生 | `student/encode_latents.py`、`train.py`（场景编码器 ≈ UVE + 视角条件 DiT，rectified flow） | `student_latents.npz`、`E:/reality-data/runs/` |
| ⑤ 评测 | `student/eval.py`（留出相机、0.5 s 后画面、模态消融、环绕 GIF） | `runs/<名>/eval/` |

`_audit_labels.json` 只存在于测试片段（`te-`/`th-`），只给 `autolabel/validate.py` 验收自动标注用；训练、教师代码不读它。

## 学生的三种监督

1. 教师轨道视角伪真值，按置信度逐位置加权。置信度 = 被真实相机实际看到（考虑遮挡）× 有激光雷达几何佐证 × 视角不超出日志相机拍到的俯角。
2. 留出相机：去掉一路输入，生成这路的真实图像。
3. 邻近时刻相机：生成 ±0.5 s 内某路相机的真实图像，运动物体框区域不计分。

教师留出 PSNR < 26 dB 的片段（多为高速）不提供 1，只提供 2、3。

## 已测数字（单个城市冒烟片段，仅供参考）

| 项 | 结果 |
|---|---|
| 位姿 ATE | ICP 2.6 cm，纯 CAN 108 cm |
| 运动物体召回 / 运动轨迹精度（IoU 0.3） | 0.88 / 0.83 |
| 整体检测精度 | 0.14（静态杂波多，并入静态背景，不影响教师） |
| 教师留出 PSNR | 城市 30.1 dB，第一个高速片段 23.3 dB |

## 已知局限

- 从高处看，路面上有白色团块鬼影，置信度偏高。原因未确认；试过占据持续性 50 m、鲁棒光度损失，都没去掉。
- 日志相机装在 1.5 m 高，路面只被以很平的角度看到，俯视画面本质上是外推（置信度会降低，但画面仍偏糊）。
- 仿真雷达是瞬时快照，没有扫描运动畸变；相机无曝光变化；Kenney 画风单一。
- 学生每帧独立生成，没有时序记忆（Tesla 式"上一帧加噪再去噪"留作后续）。
- 自车不进生成：相机拍不到它，查看器应叠加自车 3D 模型。
