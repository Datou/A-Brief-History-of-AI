# Open Reality View / dashsplat 本地试跑

这是一组隔离试验适配器，不替换现有训练、权重或 Reality View。

输入是现有日志的六路 RGB、LiDAR、CAN 和逐帧传感器检测。`sensor_log.py` 把它们转换成 Open Reality View 的日志 API；不会读取仿真真值、离线平滑轨迹或真实主体模型。动态框由现有因果检测/跟踪提供，**不同于原项目 AV2 演示中的数据集标注框**。

模型、克隆和结果位于 `C:/Users/doggi/.codex/data/reality-open-repros-20261211`。两个 Windows venv 使用系统 PyTorch，另有独立 WSL venv；包安装仅写入各自 venv，未改全局依赖。

**此前试跑不是官方等价复现。** 现在另用 `run_official.py` 完整跑完官方 AV2 示例 319 帧：Large/1036、原 CUDA、原七路标定与原始 cuboid/位姿、1440×810 和 tour。上游两项 CUDA/PyTorch parity 测试通过；Windows 完整入口出现访问冲突，Linux 复现成功，CUDA 峰值 16.31 GB、约 0.49 Hz，第 150 帧接近 README 示例。具体状态见 [复现审计](../OPEN_SOURCE_TRIAL_20261211.md)。

已确认此前的 CAN 位姿输入有米级/度级漂移。`estimate_prefix_poses.py` 只使用截至终点的传感器前缀重估轨迹；`run_orv.py --prefix-poses <file>` 仅发布该终点，保留原 CAN 虚拟相机路径以做同相机对照。上下文位姿可以被当前观测修正，这不是第 0–68 帧的在线输出。默认 CAN 路径没有改变；不会读取整段未来轨迹来冒充因果输入。

## 已固定的上游

- [Open Reality View](https://github.com/niconielsen32/open-reality-view)：`80a0db0812f22ba6ab5bfdb43d74a93427f7ce4b`
- [dashsplat](https://github.com/R44VC0RP/dashsplat)：`56c652ff96df4667009f3e7e2bb30985e1963c2f`
- [Difix3D](https://github.com/nv-tlabs/Difix3D)：`c76edc595586e16732c91ddee82f3a6d83a8a9cc`

## 运行

在仓库根目录，令 `$trial` 指向上述试验目录：

```powershell
& "$trial/venv/Scripts/python.exe" capstone/reality-view/open_repros/run_orv.py --repo "$trial/open-reality-view" --clip E:/reality-data/rgb-reviewed-20261207/te-9506-town --out "$trial/results/orv-town-quality" --profile full --ticks 70
```

`--refine` 开启原 Difix 修复模块，`--completion` 开启原通用车身补全。后者使用解析模板，不能当作车辆表面已经准确重建。默认关闭它，方便检查重建本身。`--no-depth` 是 LiDAR 插值对照。`full` 表示上游更密的采样配置；当前深度模型仍为 Small、518 输入，不冒充原生 Large/1036 最高配置。

`run_dash_raster.py` 在 WSL 调用原 `raster.cpp`，使用 ORV 在当前时刻导出的同一组几何；`run_dash_difix.py` 调用原 `pipeline.genfill.difix.Difix(ref=False)`。**这是渲染和修复组件试验，不是 dashsplat 完整场景重建结果，也不是独立几何模型对比。**

完整 dashsplat 入口的预检记录在试验目录 `dash-full-preflight.log`：缺少其 `calib/rig.json` 场景契约；还需要原训练链的轨迹、物理视图、主体/道路场景与中间缓存适配，不能只换视频路径。没有用重写的简化训练器冒充原工程。

## 验收边界

- 前四个评分时刻为帧 6–9，与现有 3D 真值使用完全相同的查询相机；额外检查积累 7 秒后的帧 69。
- 第 6–9 帧相机沿用先前 anchor=5 的 CAN 预测相机，以复用已核对真值；其他时刻为当前 CAN 位姿下的默认尾追相机。
- 新试验读取截至当前时刻的全部六路相机及历史，和旧模型的四帧未来预测**不是等输入任务**，不据此给旧模型排名。
- `extend_reference.py` 仅在预测已经导出后读取审计，生成独立 3D 验收图；`score_trials.py` 验证相机矩阵与六路原图回放，再计算未配准、未调色的 PNG 分数。GT 从不进入修复器或几何生成器。
- 原始高斯另存 `raw-*.png`。最终合成包含原项目的天空、地面填补及稳定模块；画面完整不等于已恢复相应三维表面。

## 人工审查入口

1. `sensor_log.py` / `../unified/causal_data.py`：坐标转换、动态框中心/尺寸、时序快照及可选端点位姿。默认路径已核对转换前后投影，并验证截断未来数据不会改变当前状态；端点路径明确禁止发布更早输出。
2. `run_orv.py` / `run_official.py`：相机查询、原模块绑定、平台兼容、独立官方基线。保存每帧第一次完整场景渲染，避免误存后续动态掩码渲染；不使用结束时地图回填早期帧。
3. `run_dash_raster.py` / `run_dash_difix.py`：共享几何的球形尺度转换、固定透明度，以及无真值参考的修复。它们不是原训练结果。
4. `estimate_prefix_poses.py` / `extend_reference.py` / `score_trials.py`：位姿估计只读输入前缀；真值只做事后验收，相机及回放门槛、启动期与较长历史分开计分。两片段不能代表全数据泛化。
5. `download_difix.py` / `download_av2.py`：网络分块、断点续传、长度及摘要校验；只在完整文件通过校验后删除自己的分块。下载失败保留可续传文件，不产生可用完成标志。

Difix 权重遵循 NVIDIA 研究/非商业许可证，本次仅做本地研究试验。单独下载的模型版本及文件摘要保存在 `models/difix/download-manifest.json`。

## 2026-12-12 卡通场景适配

建筑逐阶段去向、主体归属、同相机 3D 真值结果和未达标项见 [本轮报告](../CARTOON_ADAPTATION_20261212.md)。`trace_stages.py` / `analyze_trace.py` 导出和评价几何阶段；`validate_cartoon.py` 接受明确的卡通案例清单，强制核对相机与源图回放。

ORV 默认开启模 π 的主体坐标连续性，可用 `--no-stable-objects` 还原旧行为。`--merge-fragments`、`--prefix-tracks`、`--own-stationary` 和 RGB 补面/深度校准仍为显式试验选项；碎片合并虽消除了已查明的 ID 切换，但城镇中心误差中位数回退约 6cm，不默认采用。新增高分辨率回放 RGB 必须声明为额外输入；远景补面仍有浮空、缺面和白雾，尚未通过全覆盖验收。
