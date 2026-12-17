# DrivingForward-SF 官方权重零样本试跑：接口跑通，新主视角下明显不可用

2026-12-17（晚更新：评测机位改为最终拟合的 `fsd_chase_fit_v2`）　[最终视角对照](comparison-city25.jpg) · [逐帧数值](eval/report.json) · [被否决低视角的旧结果](eval-low-v1-rejected/report.json) · [高度扫描](view-sweep/)

**结论：官方 DrivingForward-SF 权重能在我们六路数据上跑通，单帧前向约 0.6 s；但在最终确定的 `fsd_chase_fit_v2` 尾追视角（车后 17.74 m、离地 5.53 m、向下 10°、focal 482 px@640×360）下，零样本输出充满黑白拉丝、大片空洞、错位墙体与残破车辆，完全达不到可用高斯教师的质量。** 2 条验证片段、8 个未来帧的单帧 SF 推理，全图 RGB L1 均值 **0.3838**、PSNR **6.91 dB**；加 MRV 风格简单剪枝后 L1 0.3886、PSNR 6.86 dB。此前按被否决的 `fsd_low_v1` 测得的 0.2448 / 9.79 dB 只作为历史，不是当前结论。

![新主视角真值 vs DrivingForward-SF 原始 vs 简单剪枝](comparison-city25.jpg)

## 1. 运行了什么

- 官方仓库 `fangzhou2000/DrivingForward`，提交 `5d0a2c7d6a6358f55318faac80e351cf75dff032`，克隆到 `capstone/reality-view/drivingforward/`。
- 官方 Google Drive 的 `weights_SF.zip`（169 MB 压缩包）解压得到 `depth_net.pth`、`gs_net.pth`、`pose_net.pth`。SF 推理只用前两个，和 mini-reality-view 的 `SingleFrame` 一样不加载 pose_net。校验过的 SHA-256：depth `5a6c8f749652938fd1afc2e5874d9fb10eb2377b40a7075c9cb188ae7ca2812a`，gs `70cd17add46a22477b5817a90c53d087e07c5cbf689622ee578372eb2277c3c5`，pose `2fad05711a55254b674ad98a7b01db21045d48ebc09c47fcbe439fc4cb38d9bc`。
- 输入：我们的 480×288 原始六路 JPEG，按官方/MRV 约定缩放到 640×352；使用标定内参和缩放后的 K；六路按官方顺序 `FRONT, FRONT_LEFT, FRONT_RIGHT, BACK_LEFT, BACK_RIGHT, BACK` 排列。由 c2e 光轴确认我们的映射为 `[c0,c5,c1,c4,c2,c3]`（起初误写左右互换，已修正；修正前后 frontal roundtrip 相同，说明结果不是左右序错误造成）。
- **坐标转换**：我们自车系为 (x 右, y 前, z 上)，DrivingForward 的 voxel space / nuScenes/DDAD 为 (x 前, y 左, z 上)。源相机外参左乘 `R_ours_to_nusc=[[0,1,0],[-1,0,0],[0,0,1]]` 后做 voxel fusion 与高斯预测；目标相机也转换到同一 canonical ego 系。W2C 的 `view` 用官方 `getProjectionMatrix`/`focal2fov` 约定。
- **纯推理适配**：Python 3.12 + torch 2.8.0+cu128 下用官方 gaussian-splatting 的 `diff-gaussian-rasterization` 源码重编 CUDA 扩展（sm_89）；不走会加载训练数据栈的 `models/__init__`；e3nn 0.6 的 Wigner-D 常数在 CPU，所以 SH 旋转在 CPU 算小矩阵再回 GPU；`pytorch3d.transforms.axis_angle_to_matrix` 在 SF 推理中未调用，只做导入占位。未改官方权重。
- `DrivingForward-SF` 每帧六个相机各自预测 depth/Gaussian，合并约 **131.8 万颗**高斯（含 3×3 flying-pixel 过滤）；约 0.6 s/帧。MRV 风格 `--clean` 只清掉低 opacity (<.05)、自车盒、镜头 1.8 m 内、尾部走廊；没有改几何/权重。

## 2. 在最终 FSD 拟合视角下的结果

目标真值来自 [out/check/reality-fsdchase-20261217](../reality-fsdchase-20261217/REPORT.md) 的同一 `fsd_chase_fit_v2` 相机、同一帧的仿真渲染（truth 不含自车，作为重建指标）。SF 单帧模式取未来帧的六路输入预测该帧目标视角，检验的是 feed-forward 新视角外推；不是多帧时序预测。两个验证片段各4帧（city 25/28/76/79，town 18/21/76/79）等权平均：

| 方法 | 全图 RGB L1 ↓ | PSNR ↑ | 地面 L1 ↓ | 车辆 L1 ↓ | 建筑 L1 ↓ |
|---|---:|---:|---:|---:|---:|
| DrivingForward-SF 原始 | **0.3838** | **6.91 dB** | 0.3296 | 0.3924 | 0.3455 |
| + MRV 风格简单剪枝 | 0.3886 | 6.86 dB | 0.3275 | 0.3923 | 0.3479 |

- 背景按 MRV 显示方式用黑色；黑洞、白色拉丝和扭曲立面主导误差。`clean` 去掉一些拉丝但同时暴露更多黑洞，没有改善。
- 同一 frame24 的前相机 roundtrip：把六路高斯按源相机参数回渲，与 640×352 源图 PSNR≈**26.44 dB**，能认出同一场景、车的形状基本正确。输入顺序、外参和渲染链基本闭合；但新视角外推严重退化，且低于 MRV 在 nuScenes 上报的 CAM_FRONT roundtrip 30.09 dB。低纹理合成外观 + 同原点环形相机布局 + 与 nuScenes 不同的视角域应是主因，但未做消融，不能断言单一原因。
- 被否决的 `fsd_low_v1` 低视角结果（L1 0.2448/PSNR9.79）在 `eval-low-v1-rejected/` 中保留：即使那个更接近训练高度的视角也不可用；现在最终视角更远更高后更差，与零样本域外推一致。也试过 2.4/4.5/6.5/9.94 m 的高度扫（`view-sweep/`），全部出现同型拉丝/空洞。
- 所以当前没有把该输出当高斯教师、没有喂给生成器、没有提升默认权重。若继续 DrivingForward，应在我们数据上按已知标定微调 SF（或试 MF 时空模式），并用同一最终视角真值验收；本轮没有做这些训练。

## 3. 复现与文件

```powershell
$py='D:\brilliant\_scratch\dfvenv\Scripts\python.exe'   # 3.12 + torch 2.8.0+cu128 + 重编的官方 rasterizer
$env:CUDA_HOME='C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8'; $env:PATH="$env:CUDA_HOME\bin;$env:PATH"
& $py -B capstone/reality-view/evaluation/drivingforward_eval.py
```

- 相机/输入/渲染适配：[drivingforward_probe.py](../../../capstone/reality-view/evaluation/drivingforward_probe.py)；评分：[drivingforward_eval.py](../../../capstone/reality-view/evaluation/drivingforward_eval.py)；高度扫描：[view_sweep.py](view_sweep.py)。
- 输出：`eval/tr-10207-city/{raw,clean}-*.png`、`eval/tr-10206-town/...`、[eval/report.json](eval/report.json)；`eval-low-v1-rejected/` 为被否决视角的旧结果；`smoke/` 含 6路源相机 roundtrip 与旧视角；`view-sweep/` 每高度 raw/clean。
- 本报告对应 `drivingforward_eval.py` 抬头 `from fsd_chase import camera as target_camera`、`TRUTH = out/check/reality-fsdchase-20261217`。权重在 `C:/Users/doggi/.codex/data/drivingforward-official-20261217/weights_SF/`，未放进版本控制。
