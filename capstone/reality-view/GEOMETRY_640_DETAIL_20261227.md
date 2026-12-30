# Reality View · 640×360 车型、屋顶和实测纹理

## 追加实验 · 路灯断裂

[原版](C:/Users/doggi/.codex/data/reality-geometry640-20261227/detail/tr-10207-city-f25-yaw-45/reconstructed.png) · [修复版](C:/Users/doggi/.codex/data/reality-geometry640-20261227/poles/tr-10207-city-f25-yaw-45/reconstructed.png) · [真值](C:/Users/doggi/.codex/data/reality-geometry640-20261227/reference/tr-10207-city/-45/truth-00025.png) · [几何参数和支持点](C:/Users/doggi/.codex/data/reality-geometry640-20261227/poles/tr-10207-city-f25-yaw-45/geometry.json) · [评分](C:/Users/doggi/.codex/data/reality-geometry640-20261227/poles/metrics.json)

城市第 25 帧 −45° 的灯杆可测至约 4.89 米。用第 5、11、16、20、23、25 帧的激光束和配准位姿找连续竖直点簇。附近两盏远灯提供高度和灯臂跨度参考，估计近灯高度 6.65 米、灯臂水平跨度 2.06 米。弯头、灯座和端头用规则网格拟合，几何形状存在多解。保留远灯实测表面。额外排除深度突变处缺少邻域支持的远距采样，可能损失远景细节。没有使用仿真路灯资产。

在用户圈选位置对应的原图矩形 x∈[550,630)、y∈[45,265) 内，RGB L1 从 0.16180 降至 0.13723，深度命中从 56.66% 提至 70.18%。统计包含背景。21 个视角全图平均 L1 从 0.05758 降至 0.05682，12 张改善、7 张不变、2 张退步。退步为 city 第 41 帧 0° 和 town 第 76 帧 −45°。这组结果包含开发过程中使用的机位。保留可选开关，未改默认路径。

在下方环境准备完成后，运行 `& $py -B evaluation/geometry640_detail.py --repair-poles` 和 `& $py -B evaluation/geometry640_poles_score.py`。新增 3 项测试，总计 26 项通过。

[同机位交互对照](C:/Users/doggi/.codex/data/reality-geometry640-20261227/detail/index.html) · [逐张指标](C:/Users/doggi/.codex/data/reality-geometry640-20261227/detail/metrics.json) · [前版和环境准备](GEOMETRY_640_20261227.md)

## 城市第 25 帧，−45°

![本次重建](C:/Users/doggi/.codex/data/reality-geometry640-20261227/detail/tr-10207-city-f25-yaw-45/reconstructed.png)

![同机位无自车真值](C:/Users/doggi/.codex/data/reality-geometry640-20261227/reference/tr-10207-city/-45/truth-00025.png)

主楼的拱形屋顶、绿色货车的斜后斗已恢复大致形状。远景缺失、墙面接缝、灯杆断裂、路肩锯齿仍然明显。红灯队列的 [重建](C:/Users/doggi/.codex/data/reality-geometry640-20261227/detail/tr-queue-10300-city-f69-yaw-45/reconstructed.png) 和 [真值](C:/Users/doggi/.codex/data/reality-geometry640-20261227/reference/tr-queue-10300-city/-45/truth-00069.png) 还可见漏车、车身朝向和长度估计问题。

## 与上一轮相同的 21 张开发图

三段仿真采集，共 9 个时间点 × 3 个视角。沿用上次的可见性审核，6 张不计分。评分只用无自车当前帧，未验证未来八帧或实时性能。已据这些样本查错并调整参数，无独立盲测。21 张全图 L1 和车辆 L1 都降低，车辆轮廓 IoU 仍有 6 张下降，建筑 RGB L1 有 3 张未改善。

| 逐步增加功能 | 全图 L1 ↓ | 车身 L1 ↓ | 车身 IoU ↑ | 建筑 L1 ↓ | 高处深度命中 ↑ |
|---|---:|---:|---:|---:|---:|
| 上版，带深度引导 | 0.06788 | 0.16762 | 0.8194 | 0.15268 | 45.35% |
| 车型和部件 | 0.06535 | 0.12971 | 0.8557 | 0.15266 | 45.35% |
| 再调整屋顶与墙面 | 0.05811 | 0.12973 | 0.8557 | 0.12320 | 60.48% |
| 再加相机纹理和侧面镜像 | **0.05758** | **0.12263** | **0.8557** | **0.12264** | **60.48%** |

各列按真值区域的像素汇总，RGB 为 0–1 的平均绝对误差。车辆含汽车、摩托车，按二值掩码统计。轮廓精确率 87.26% → 92.75%，召回率 93.08% → 91.71%。整栋建筑的深度命中率 65.79% → 73.74%。高度由评价相机和真值深度反投影，超过 4.5 米的建筑像素包括高墙、屋檐和屋顶。命中容差为 10 厘米加真值轴向深度的 2%。

## 实现及边界

- [重建入口](evaluation/geometry640_detail.py) 使用原有传感器缓存和固定标定，六路 RGB、LiDAR、CAN 截止当前帧。保留相同的 BEV 检测器和单目深度引导以对齐基线。仿真参考图和上版结果只在[独立评估](evaluation/geometry640_detail_score.py)读取。
- [车型拟合](evaluation/geometry640_profiles.py) 使用点云横截面、上部轮廓、前后面平整度及色块估计车厢、窗户、轮拱、灯具。观测不足时采用长度和形状先验，轮廓不保证对应具体车型。亮车窗和车漆容易混淆。
- [屋顶拟合](evaluation/geometry640_roofs.py) 从观测立面估计墙宽、屋檐和挑出距离。在观测截断时用跨度估计拱高，深色斜面使用分段斜顶先验。保留高密度屋檐测量。局限包括街道方向假设、建筑重叠、挡住镜头的墙面和不可见背墙。
- [纹理映射](evaluation/geometry640_texture.py) 按相机扇区、深度一致性、观测方向和距离取样，对车辆按局部坐标跨帧匹配，并对车侧允许较低权重的镜像推断。21 张共 242,759 个预测车身像素，27.36% 的新增实测纹理权重大于零，另有 8.69% 使用镜像。按混合权重累计分别相当于 12.48% 和 2.64%。其余部位仍主要依靠拟合几何与分区颜色。两种权重图独立保存，黑色不表示缺少原始传感器信息。
- 两组版本输出分目录保存，默认推理不变。对照页左上方滑块可切换真值、前版或关闭新增纹理映射的图。23 项回归测试通过，另用本地 Chromium 检查 21 个视角中所有图片均可按 640×360 加载。

## 复现

保留前版准备好的 DLL、传感器缓存、results 和 reference。在项目目录执行下列命令。

```powershell
$py = "$HOME/AppData/Local/Programs/Python/Python312/python.exe"
$env:OPENBLAS_NUM_THREADS = '1'
& $py -B evaluation/geometry640_detail.py
& $py -B evaluation/geometry640_detail_score.py
& $py -B evaluation/geometry640_detail_gallery.py
& $py -B -m unittest discover -s evaluation -p 'test_*.py' -v
```
