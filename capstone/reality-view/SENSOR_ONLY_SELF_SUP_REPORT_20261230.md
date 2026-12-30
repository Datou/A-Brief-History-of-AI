# 纯传感器自监督重建阶段报告

## 目标

推理阶段只使用 RGB、LiDAR 和 CAN。训练过程不读取 geometry640 teacher_scene、仿真真值图或真值物体身份。多帧传感器观测经过 CAN 自车运动补偿后，后一帧作为额外观测，提供自监督信号。

## 已实现

- `evaluation/build_sensor_capture_cache.py`
  - 为新采集片段生成 LiDAR 检测缓存。
  - 用较早的多帧 RGB、LiDAR、CAN 建立输入。
  - 用最后一帧的实测路面作为 photometric holdout。
- `evaluation/train_sensor_selfsup.py`
  - 多帧 RGB 一致性损失。
  - LiDAR 观测表面 RGB 一致性损失。
  - 相机和 LiDAR dropout 一致性损失。
  - 车辆、行人和屋顶残差的稳定性正则。
  - 从随机权重训练了 200 步，使用 CUDA。
- `evaluation/sensor_selfsup.py`
  - 多帧实测表面体素融合。
  - 重复观测支持数作为置信度。
  - 实测表面优先融合，低置信度建筑补全不能覆盖可靠观测。
- `evaluation/geometry640_vehicles.py`
  - 增加独立的行人低多边形代理，不再把行人从动态场景中直接删除。
- `evaluation/scene_gpu.py`
  - 支持行人 owner=4。
  - 增加实测表面优先的渲染后融合。
- `evaluation/sensor_predict.py` 和 `evaluation/sensor_blind.py`
  - 不依赖 scene-v2 的 teacher package。
  - 只读取新的 RGB、LiDAR、CAN 片段和传感器派生检测。

## 未见场景复测

输出目录是 [sensor-v3](D:/brilliant/out/check/sensor-v3)。

| 项目 | 结果 |
|---|---:|
| 未见片段 | 3 个 |
| 未见帧和视角 | 15 帧，45 个角度 |
| LiDAR 检测到摩托车的帧 | 15/15 |
| 生成摩托车几何的帧 | 15/15 |
| LiDAR 检测到行人的帧 | 5/15 |
| 生成行人代理的帧 | 5/5 个检测帧都进入场景状态 |
| 行人最终可见像素的帧 | 2/5 |
| 含建筑表面的帧 | 15/15 |
| 场景构建中位耗时 | 9.77 秒 |
| GPU 上传中位耗时 | 约 0.20 秒 |

行人最终可见像素低于检测帧数，主要是因为部分行人位于当前轨道相机背面或被车辆遮挡。传感器场景状态已经保留了行人代理，下一步需要增加遮挡处理和动态目标的视角查询验证。

## 实测表面融合检查

在 `unseen-305404-city-f54 yaw+37°` 上，打开实测表面优先融合相对于关闭融合产生了 29,579 个 RGB 像素变化，owner 变化 3,996 个像素。渲染后的实测建筑表面约 37,740 像素。

这项融合只允许实测表面覆盖建筑 owner=8，并使用重复 LiDAR 支持和深度容差过滤。地面和动态车辆不会被这个后处理覆盖。

## 640×360 示例

![纯传感器未见场景输出](D:/brilliant/out/check/sensor-v3/sensor_only_gallery.png)

单张输出示例也保存在：

- [unseen-305403-town f18 yaw+37](D:/brilliant/out/check/sensor-v3/blind/unseen-305403-town-f18/yaw37.png)
- [unseen-305404-city f54 yaw+37](D:/brilliant/out/check/sensor-v3/blind/unseen-305404-city-f54/yaw37.png)
- [unseen-305405-town f18 yaw+12](D:/brilliant/out/check/sensor-v3/blind/unseen-305405-town-f18/yaw12.png)

## 重要限制

当前指标是传感器闭环指标，不是真值准确率。新片段的隐藏真值没有被模型读取，也没有用来计算 IoU。检测数量来自 RGB、LiDAR 派生检测器，渲染数量来自场景 owner 缓冲区，因此它们只能证明流程已经保留车辆、摩托车、行人和建筑候选，不能证明几何形状已经准确。

当前训练只用了两个学习片段和 200 步，属于可运行的自监督原型。车辆和建筑的质量主要仍然来自传感器几何拟合，网络自监督部分目前主要学习路面纹理残差和稳定性。需要更多真实片段、更长训练和目标级跨帧一致性，才能进一步提升形状补全质量。

## 下一步

1. 用跨帧目标匹配直接计算车辆、摩托车和行人包围体的 LiDAR 支持损失。
2. 对行人加入可见性预测和遮挡状态，避免把不可见等同于漏检。
3. 对建筑把实测墙面、屋顶边缘和推断墙体分层保存，禁止低置信度墙体覆盖实测细节。
4. 增加 20 个以上未见片段，再决定是否进入更长时间的纯传感器训练。
