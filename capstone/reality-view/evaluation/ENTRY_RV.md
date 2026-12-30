# 泊车场景回放

在 evaluation 目录用 PowerShell 运行以下命令。新名称会采集一段仿真闭环录像，已有且匹配的名称会复用采集结果并重新渲染。运行环境沿用本仓库的 JEV、Chrome、Node、CUDA Python、FusionNet 权重、shared-rv/rv.pt、unified 下的自车模型和光栅化 DLL。视频需要 FFmpeg、FFprobe 和微软雅黑。

```powershell
./run_entry.ps1 -Name garden1 -Seed 552819 -Side right -Benchmark
```

加上 `-Reference "本地原片路径"` 会重新裁剪用户提供的那段中控实拍。裁剪框和切换时刻按这段 568×320 参考片标定。上方按实拍画面约 4.92 秒、下方按倒挡触发时刻对齐。相同速度比例持续播放，较短的下方片段在最后一帧定格。封装 30 fps 不改变传感器采样率。

- entry_landscape.js 只在采集进程内布置场地。新增景观参与相机和激光雷达渲染，车辆动力学仍使用原仿真器的碰撞逻辑。
- entry_movie.py 逐包重算动作、路径和视角，核对采集记录。shared 目录存基线，environment 目录存多帧地图和静止目标遮挡保持版。两版都从六路相机、LiDAR、CAN 和标定生成，最后加自车、选中车位和意图。
- entry_score.py 在预测写完后比较同机位、无 HUD 的图。scores.json 按像素累计归一化 RGB 平均绝对误差，背景取标签 0，车辆取标签 1。同一录像反复调试的结果属于回归检查。
- entry_bench.py 使用录像回放，分别测串行、不限速异步和 5 Hz 定时异步。驾驶端校验每条控制指令，显示端最多暂存一个最新包。计时含编码器和输出读回，不含仿真采集、保存 PNG 或视频编码。丢弃显示包也会减少地图更新次数。
- 用 `python -B test_entry_runtime.py` 检查队列覆盖、故障回传和遮挡过期。

