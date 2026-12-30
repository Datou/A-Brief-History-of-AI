# Reality View 如何从传感器生成泊车画面

[正常速度上下对照录像](media/parking-fv-rv-1x.mp4) · [运行与复现](evaluation/ENTRY_RV.md) · [共享模型训练](evaluation/SHARED_RV.md)

![驾驶与 RV 共享感知架构](media/parking-architecture.svg)

## 一帧画面怎么来

1. **共享一次感知计算。** [StreamEncoder](evaluation/shared_stream.py) 缓存六路环视图和 LiDAR 的特征。[FusionNet](evaluation/shared_model.py) 把它们投到同一张俯视网格，按 CAN 估算的位移与旋转对齐最近 0.8 秒内的三个时刻。运动物体附近降低历史权重，减少拖影。
2. **驾驶读取语义和占据。** [停车策略](evaluation/aisle_policy.py) 还会查原始点云和车位白线，连续确认空位，生成转向、油门、制动及规划路径。这个版本适用于直通道和垂直车位，轨迹、阈值和控制律由程序给定。
3. **显示读取同一份特征和实测数据。** [车辆跟踪](evaluation/vehicle3d/tracks.py) 用 CAN 补偿自车运动，按目标关联历史点，拟合车身尺寸、朝向和车窗区间。[表面地图](evaluation/surface_atlas.py) 用 LiDAR 检查地面是否可见，再把相机颜色写入 5 厘米网格。高处结构保留各 10 厘米网格的最高观测。树背面和遮挡区仍可能缺失。
4. **改变相机，重新投影。** 每个像素查询对应的地面颜色、点云表面、天空和共享特征。32 通道进入卷积头，输出 4 个颜色混合权重、3 个 RGB 残差和 1 个辅助逆深度值。[合成器](evaluation/vehicle_display.py) 再按深度组合实测纹理、车体网格和解码结果。高俯角下地面优先来自纹理地图。自车、悬浮路径、目标车模最后叠加，不参加训练与画质评分。

## 哪些部分学出来，哪些部分是程序

FusionNet 使用现有权重。[RV 训练](evaluation/shared_train.py) 冻结感知骨干，用下一时刻的相机与 LiDAR 计算颜色、边缘、深度和目标区域损失。当前推理链未接入 Painter、coarse 图片或 geometry640 教师。几何跟踪、地面融合、车位识别和 HUD 仍有程序规则。仿真第三视角真值供独立评分。

[采集](evaluation/entry_drive.py) 时控制器逐步驱动仿真器。[回放基准](evaluation/entry_bench.py) 另行验证异步执行，驾驶线程按包产生指令，RV 使用独立 CUDA 流和容量为一的待处理队列。显示过载会跳过旧包，可能损失部分地图观测。此测试不包含实时传感器采集耗时。

## 如何读录像

上方是用户提供的中控实拍裁剪，原素材标注 3 倍速，因此按原片速度的三分之一播放。下方是仿真泊车的 111 帧 RV，以每秒 5 帧展示。两段画面按开始切换俯视的时刻对齐，场地、路线和停车时长不同。下方结束后标明定格。30 fps 是视频封装帧率。
