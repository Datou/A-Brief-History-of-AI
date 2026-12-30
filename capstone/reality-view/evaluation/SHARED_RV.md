# FusionNet 共享感知与 RV 复现

从仓库根目录运行 PowerShell 7。当前脚本使用仓库内的 _audit/jev、Chrome、Playwright 和 capstone/bev-poc/model/fusion-v5.pt。本机为 Python 3.12、PyTorch 2.8.0+cu128、NumPy 2.2.6、OpenCV 4.13、Node 25.4 和 RTX 4090。已有脚本 run-reality.mjs 写死了 D:/brilliant 和 Chrome 路径，换机器时须核对。端口 5189 运行本地仿真，8797 和 8798 接收片段。

```powershell
# 完整采集、训练、冻结、评分和显示复测。已有采集会复用。用新目录可保留旧实验。
./capstone/reality-view/evaluation/run_shared.ps1 -DataRoot D:/brilliant/out/check-reproduction

# 使用默认 out/check 下已冻结的网络、数据与评分，只重跑显示和专项测试。
./capstone/reality-view/evaluation/run_shared.ps1 -DisplayOnly
```

输出在 DataRoot 下的 shared-rv 目录。打开 index.html 查看 72 组无自车原图和参考图，打开 display.html 查看消隐前后和行人专项测试。每张单图都是原生 640×360。冻结清单里的 display 是早期走廊裁切基线。当前界面使用 display 子目录中的 after 图，由 ui.json 单独锁定。

## 数据与模型

1. shared_data.py 按种子和距离图文件摘要验证拆分。训练 7 条，验证 2 条，测试 3 条。以 split.json 为准。旧实验中用作测试的 305403–305405 和 318501–318504 在本实验中属于开发数据。新测试 436701–436703 不参与 RV 训练和模型选择。三条录像来自同一仿真器，地图元素、道路模板和车型可以复用。没有验证预训练骨干的整个历史数据集。
2. 六路相机和 LiDAR 在 t−4、t−2、t 采样，以 CAN 积分对齐。标定和时间戳来自传感器日志。night-input 为相同轨迹重新渲染的六路夜景传感器，包含三维灯光、雾和光束。仿真轨迹只用于采集或生成评价参考。没有真实夜间录像或昼夜连续切换验证。
3. shared_model.py 复用冻结的 FusionNet 和标定投影，融合三帧时空特征。驾驶侧导出 256×256 的语义与占据两个 uint8 平面，按此顺序存入 drive.bin。没有连接控制器闭环。RV 直接查询共享特征、实测点色和环视图，用小型卷积网络预测颜色混合、残差和辅助逆深度。查询姿态可连续改变。没有 Painter、旧 coarse 缓存或 geometry640 教师。固定白车来自显示用通用模型。
4. shared_train.py 用下一时刻六路实测相机和 LiDAR 自监督训练 1100 步。动态区域按投影连通块采样，未建立真实跨帧目标 ID。预训练 FusionNet 有自己的监督来源。shared_eval.py 锁定模型与输入摘要，并生成无自车预测与置零 12 个共享特征通道的对照。shared_score.py 核对输出后独立回放参考。置零对照仍然使用语义和传感器几何。L1 为 RGB 通道和像素的归一化绝对误差均值，无法解释为正确率或驾驶安全性。
5. shared_display.py 在显示层对近地盲区用邻近可见路面插值。用自车深度与静态前景连通域相交判断遮挡。以自车轮廓较长边的 54% 为拓展距离，另加 24% 渐隐带。对道路参与者和近处独立 LiDAR 点簇，从点云轮廓到地面做投影保护。显示消隐只在本次查询中有效。旋转复测使用 +37°、+24°、+37°。灯杆与信号灯可混淆，因此仅考虑狭长、非高亮的杆段。仍有启发式阈值。

## 验收范围

- shared_sweep.py 在三个测试片段各取四帧，每帧查询 24 个角度。shared_audit.py 对所有发生消隐的画面查验可见交通参与者掩码。普通片段没有逐帧行人真值日志，行人位置依赖仿真回放。
- shared_people.mjs 在拍摄瞬间布置 4 名站立行人，同步采集相机、雷达和审计姿态。shared_people.py 先保存预测，再逐帧独立回放。436702 为回归用例，446804 使用额外的受控种子及偏移 7° 的角度。均为白天，行人相对自车位置固定，不覆盖自然走动、密集人群或实车场景。
- 保护检查要求开启消隐后的改动像素与参考图中可见车辆、摩托车和行人的交集为零。前后使用同一套近地补空和白车模型。测试只衡量消隐这一步，无法证明原始重建中的人车已完整显示。动态掩码包括车辆、摩托车和行人，dyn_hit 表示和行人真值的像素交集，不能视作行人识别率。
- 运行 test_shared_display.py 检查保护优先、无法分类的点、投影保护与视角恢复。display-summary.json 汇总专项数据，score.json 保存物理视图 L1 和编码、查询耗时。查询耗时不含自车叠加和消隐。

## 分层消隐与新场景

先打开 shared-rv/layers/index.html。上半页展示 61 个角度的白天和夜间预览。下半页可以切换 96 组同帧对照，分别查看关闭消隐、仿真原始遮挡和仿真隐藏建筑。页面不需要服务器。浏览器加载测试覆盖 410 种组合。

要让 GPU 按鼠标角度现场生成一张图，从仓库根目录运行以下命令。默认使用最新冻结的权重和验证集夜景。鼠标横拖旋转，A、D 微调角度，空格切换消隐，Esc 退出。程序固定一帧传感器上下文，旋转时重复使用共享特征。它不播放连续录像，也不发送车辆控制指令。

```powershell
$python="$env:LOCALAPPDATA/Programs/Python/Python312/python.exe"
& $python -B ./capstone/reality-view/evaluation/shared_live.py
& $python -B ./capstone/reality-view/evaluation/shared_live.py --clip ./out/check/shared-rv/people/stress-457905-city --frame 55 --light day
```

1. shared_layers.py 计算自车深度与静态遮挡物的交集，按连通区域和相交面积渐隐。近处独立 LiDAR 点簇与共享 BEV 动态区域构成立体保护范围，动态语义点和保护范围内的点均保留。仅对本视角临时剔除遮挡点，再让同一个 RV 解码器查询第二层。驾驶感知结果逐次校验不变。推理仍然使用 RGB、LiDAR、CAN 和传感器标定，显示自车由固定几何模型绘制。
2. shared_layer_test.py 先锁定同一次查询的关闭与开启结果，避免跨运行舍入误差。两条已有受控路线是开发数据。新路线 457905 的行人相对位置随时间变化，仍采用站立姿势。4 帧 × 8 个角度共 32 组，只测试白天。已查看结果后该序列用于回归，继续调参时请另留新路线。审计见 layers/audit.json。这里统计仿真物理视图中原本可见者。多次出现的同一物体按每帧每视角分别计算。分层版会重绘前景墙后的像素，与保守版的二维锁定指标不可混用。
3. shared_reveal.mjs 在预测锁定后对同一批姿态额外隐藏建筑，保留其他物体和自车。shared_reveal_score.py 检查原始人车掩码投影一致性，再只计原来为建筑、关闭建筑后变成人车的区域。layers/reveal.json 的分母为全部这些像素，包含局部开口外的未变区域。该诊断图没有进入训练和推理。它不表示真实场景中有透视能力。
4. shared_fast.py 共用前后层路面插值、缓存视角和自车深度，使用 CUDA 合成。bench_shared_fast.py 将同场景、同权重、同机位的两种实现逐张比对，检查被移除的点数、共享驾驶输出与 RGB 差异。layers/speed.json 的 query_ms 为已生成时空特征且已缓存相机参数的视角查询，含图像回传。encode_ms 包含从磁盘读三组相机和雷达的时间。prepare_ms 为每份共享状态预计算保护体的耗时。统计包含首次冷启动。shared_live.py --smoke 还检查 48 个未缓存的任意角度及返回原视角后的一致性。
5. 完整复现脚本将重新生成评测和测速数据。若使用 -DataRoot 指定新目录，运行 shared_live.py 前设置相同的 RV_DATA 环境变量。预先安装的 Python 环境和 FusionNet 权重需另行具备。没有实车验证或夜间行人专项验证。


## 连续回放与整片建筑消隐

`stream_replay.py` 默认运行 road 模式。截图场景是 457905 的第 36 帧，+49°。本地对比页位于 `out/check/shared-rv/stream/walls/index.html`。可直接打开，切换 91 个预渲染角度和另外 32 个视图。左图始终使用相同版本的实测表面与局部开洞，右图仅改变建筑消隐策略。模拟器原图与关闭建筑后的参考图分别用于检查物理遮挡和墙后内容。白色自车是显示模型，与仿真中的绿色车外形不同。

从仓库根目录用 PowerShell 7 运行。完整流程还依赖 PATH 中的 ffmpeg。指定自定义数据目录时，后续命令也要设置相同的 RV_DATA。

```powershell
$ev = "./capstone/reality-view/evaluation"
$python = "$env:LOCALAPPDATA/Programs/Python/Python312/python.exe"
$env:RV_DATA = (Resolve-Path ./out/check).Path
$root = "$env:RV_DATA/shared-rv"

# 已有数据直接查看。拖动旋转，空格暂停，W 切换 road、all、local，C 关闭或恢复消隐。
& $python -B "$ev/stream_replay.py" --clip "$root/people/stress-457905-city" --start 36 --yaw 49 --paused

# 已有冻结的 stream/layers/lock.json 和仿真参考图时可独立重跑
& $python -B "$ev/wall_review.py"
node "$ev/test_wall_review.mjs" $root
& $python -B "$ev/stream_replay.py" --clip "$root/people/stress-457905-city" --video "$root/stream/road.mp4"

# 从采集开始全流程复现。以下命令为独立入口，使用新目录保存实验。
& "$ev/run_shared.ps1" -Stream -DataRoot D:/brilliant/out/check-stream-reproduction
```

* `shared_stream.py` 缓存最近 5 个包的 FusionNet 特征，每次取当前、前 2 和前 4 帧。切换片段、光照或时间倒退时清空缓存。按相邻 LiDAR 深度连续性加密实测表面并融合 RGB。没有新增网络训练。D 键单独切换实验性表面加密，会替代默认建筑消隐，按 W 回到建筑模式。
* `stream_walls.py` 在俯视网格上聚合高于地面 0.4 米、有结构语义且跨度足够的连通点簇。road 将预测车道线和人车所在的网格投影到画面，再加上自车轮廓。当前方建筑比目标近 0.15 米以上且至少覆盖 12 个不同像素，就从该视角的临时点集中移除整个连通簇，重新渲染。all 对所有识别出的结构簇执行同一操作。两者保留人车点和保护体，沿用局部消隐处理剩余树木、灯杆等遮挡。local 只用原局部消隐。连通簇是几何近似，相邻楼体可能黏连或断开，识别错误也会影响保护范围。看不见的表面没有可靠纹理时会残留空洞、拖影或阴影。
* `stream_eval.py` 对 469106、469107 两条白天仿真路线先保存原版与实测表面预测并锁定，再生成参考图。人物位置随时间改变，仍是站姿。原始结果见 `stream/scores.json`。速度统计 `stream/speed.json` 和可选的 `stream_speed.py --exact` 只覆盖原局部消隐，不代表整片建筑模式的速度。
* `wall_review.py` 使用上述已看过的数据复测，结果在 `stream/walls/results.json`。程序校验驾驶输出未改变、待移除区域不含保护点、回转时最大通道误差不超过 1。behind 只统计物理视图为建筑、关闭建筑后为车、摩托或行人的区域。visible 统计物理视图可见的同类像素。按像素加权的 RGB 平均绝对误差以 0 到 1 为单位。32 个视图中只有 469107 的 +53° 四帧贡献 behind 指标，不能据此声称新盲测通过。参考图只用于生成对照和评分。此模式尚未复测夜间和实车。


## 共享驾驶规划与 RV 显示层

本轮入口为 `drive_replay.py`。原有 `stream_replay.py` 保留旧基线，便于复测。依赖 Windows x64、MSVC、ffmpeg、Node、Chrome、项目的 Python CUDA 环境、已有的 FusionNet 和 rv.pt。请保留子模块 `_audit/jev/src/gpu-lidar.js` 的骨骼蒙皮修正，否则行人可能在 RGB 中垂臂，在 LiDAR 中却处于绑定姿势。已有旧数据没有改写。

```powershell
$ev="./capstone/reality-view/evaluation"
$python="$env:LOCALAPPDATA/Programs/Python/Python312/python.exe"
# 有冻结记录时核对摘要并重做评分、测试、导出。无记录时先采集并冻结。
& "$ev/run_drive_view.ps1"
# 直接交互。E 切换原始 RV、加自车、加自车和蓝条。W 切换建筑模式，C 切换消隐。
& $python -B "$ev/drive_replay.py" --start 55 --yaw 61 --height 0.35 --paused
# 用新目录做全流程时，先运行 run_shared.ps1，再给 run_drive_view.ps1 传相同的 -DataRoot。
```

1. `shared_train.record` 使用下一时刻车辆传感器的 RGB 和 LiDAR 监督。此轮没有训练新权重。自车网格和意图条均未加入训练，也不进入 FusionNet 或 RV 解码器。每帧只运行一份时空编码。RV 使用 shared、drive、真实传感器采样和相机标定。驾驶分支使用同一份 drive 语义和占据预测及 CAN 速度。
2. `drive_surface.py` 检查历史点和当前雷达可见空域，近场低矮非静态类别优先使用当前扫描。半径 5.5 米内缺少实测纹理时，按横向 10 厘米分组，从纵向邻域雷达地面回波取 RGB 中位数。已有纹理优先。仅对同深度支持的窄缺口插值，车辆轮廓改善仍有限。旧版的几何轮廓仍作为静态遮挡消隐的检测区域，并不绘制到原始 RV。
3. `drive_intent.mjs` 调用 drive-harness 的 BevBaselinePolicy、validateAction 和 TrajectoryController，输出当前局部规划与控制建议。录像没有导航和信号相位，使用直行假设、10 m/s 上限、无路口控制的局部配置。每帧独立处理，3 秒内每 0.2 秒一个轨迹点。只离线回放，未将控制命令写回仿真器。没有验证真实驾驶、导航转弯或交通灯处理。检测抖动可导致规划反复变化。
4. `DriveView.reconstruct` 返回裸图及遮挡信息。之后 `overlay` 将轨迹投到路面上方 0.35 米，并在地面绘制淡投影。自车使用 `loadKenneyHeroCar()` 的 SUV 网格、顶点色和简化光照。两层均可关闭，不读取目标视角或未来路径。遮挡保护依赖重建精度。
5. 输出位于 `out/check/shared-rv/unified`。482319 用于检查修复，482321 为一条新白天仿真路线，四帧四角度，横穿行人采取移动站姿。先锁定输入、代码、权重和图片，再由仿真器生成参考。锁内有本机绝对路径，迁移时重新生成。比较同一份已修正采集数据的旧、新重建。两者都不加自车和蓝条，按无自车真值的可见类别统计归一化 RGB 绝对误差。vehicle_edge 为车辆掩码 5×5 形态梯度，person_rim 为行人掩码向外 9 像素内的地面。它们衡量区域像素误差，不衡量检测正确率。每组图片中的 before、rv、ego、hud 分别为旧裸图、新裸图、新图加自车和最终显示。crossing.mp4 为 76 帧双画面，crossing.json 保存同期轨迹、控制建议和耗时。耗时含读盘、编码、规划、渲染和回传，排除视频压缩。


## 实际闭环与周车补全

从仓库根目录用 PowerShell 7 运行。复用上一节的传感器配置、CUDA 模型、MSVC 光栅器和自车显示资产。依赖仿真子模块当前工作区，含 GPU LiDAR 蒙皮修正。

```powershell
$ev = "./capstone/reality-view/evaluation"
# 已有完整结果时校验哈希并重做评分、视频和浏览器测试
& "$ev/run_loop.ps1"
# 用新目录名从头复跑相同种子。仿真器启动时会使用本机 5189 端口。
& "$ev/run_loop.ps1" -Name reproduce02
# 在已有横穿回放数据上比较旧规划和新规划
& "$env:LOCALAPPDATA/Programs/Python/Python312/python.exe" -B "$ev/loop_temporal.py"
```

* 第二批闭环入口是 loop_second.py。loop_run.py、loop_sim.mjs、loop_cars.py 保留第一批实验的独立版本，供复核 holdout1。第一次用了固定玻璃色，车尾朝向受车顶凸起干扰，三条路线加权车辆区域误差上升了约 7.2%。该批已用于开发，不能与第二批合并报告为独立盲测。
* loop_traffic.mjs 使用仿真手动模式，以 20 Hz 更新车辆动力学，前车与侧车按照世界坐标轨迹移动。前 4 个间隔保持制动，用于建立历史。之后每一份六相机 RGB、128 线 LiDAR、CAN 速度与横摆角速度只运行一次共享编码。来自同一状态的 RV 和驾驶分支分别输出显示图以及未来 3 秒的局部轨迹。控制器 5 Hz 更新，指令保持四个物理步。仿真时钟等待推理结束，未模拟传感器或计算延迟。姿态、其他车辆真值、碰撞和距离读数只在仿真器与评测端使用。
* loop_policy.mjs 使用 drive-harness 的 BevBaselinePolicy 与 TrajectoryController。沿当前车身方向取直行参考，车道偏移采用 0.25 更新系数，保留控制器状态。遇到更近的障碍立即采用。障碍消失或距离突然增加超过 1.75 米时，按自车行程更新上次的距离，最多等待连续三个新包确认释放。包间断、时间倒退和过期时重置。loop_temporal.py 含丢包、距离突变、过期制动和回放检查。previous 是旧无状态策略，raw 是新策略车道平滑后的原始障碍检测，stable 是加入释放延迟的结果。该回放只用于比较相同输入下状态切换次数。
* loop_surface.py 取共享 BEV 判定为汽车的当前实测点，在俯视网格分组，拟合朝向、尺寸、车窗高度带、车顶范围，用 geometry640_vehicles.Body 构造带轮胎的分段三维网格。只看见端面时借助宽长比例外推，姿态由车身下半段主轴估计。颜色来自同高度实测值。按深度和邻域支持程度混合，保留靠前的实测表面。此处仍有形状先验，未训练新模型，周车未使用仿真网格。自车 SUV 和离地 35 厘米的轨迹最后叠加。为了让评测与物理视图配对，这批关闭了建筑消隐。
* 第二批预先选用 495711、495712、495713 三个新种子。每条 56 帧、51 个控制间隔，5 个抽样时刻分别为第 8、17、26、38、50 帧，每个时刻对比 −19°、+6°、+21°。先记录预测文件摘要再在同一仿真时刻渲染无自车参考。loop_report.py 对照每次实际应用的控制，核对模型与输出摘要，计算可见周车、内区、边缘、行人、背景和全图的 RGB 平均绝对误差。边缘为 5×5 形态梯度，含物体外侧像素。统计按像素加权。lat 为相对起始行驶轴的最大横向偏移，minGap 仅为本车与同车道前车纵向的净车距。
* 结果在 DataRoot/shared-rv/loop/holdout2。index.html 提供同帧四图对照，loop.mp4 为三段 5 Hz 回放。scores.json 汇总评分，每个场景的 actions.json 记录 52 次查询和轨迹，audit.json 是仅供评测的仿真回执。最后一次查询没有下一帧，故不计入实际施加命令数。测试为受控白天直路，限速设为 5 m/s，没有弯道、交叉口、信号灯或实车测试，也未验证基础模型的全部历史训练数据是否含相同地图元素。



### 第三批道路测试 holdout3

当前 run_loop.ps1 调用 loop_validation.py，使用 loop_second.py 的闭环接口和 loop_visibility.py 的三维补全。根据传感器和观察相机相对周车的夹角给模板加权，优先保留实测表面。三条新路线种子为 498821、498822、498823，检查第 11、19、25、36、43 帧，偏航角为 −26°、+6°、+23°。输出在 DataRoot/shared-rv/loop/holdout3。三组各 51 条控制回执一致，仿真没有报告碰撞。跟停最小纵向净距 3.09 米，跟车重启在第 37 帧恢复到 1 m/s 以上，礼让行人在第 25 帧停稳、第 36 帧恢复到 1 m/s 以上。另一次固定输入回放的障碍状态切换从 4 次减到 2 次，在仅使用平滑车道的新策略中已降至 2 次，不能将改善单独归因于延迟释放。

45 组同帧对照中，车辆区域 RGB L1 从 0.15860 降至 0.12984，39 组改善，6 组不变。轮廓误差平均降低 1.74%，其中 7 组变差。全图误差降低 1.19%，行人区域无变化。详情见 scores.json。

## 自动泊车与俯视 RV

在仓库根目录用 PowerShell 7 执行。环境同 run_loop.ps1，需要可运行的 JEV、Chrome、Playwright、Node、ffmpeg、Python 3.12、PyTorch CUDA 和上一节的权重。脚本按需启动本地 Vite，已有产物会复核后重新生成页面与视频。新名字会重新采集相同的四个场景。

```powershell
$ev = "./capstone/reality-view/evaluation"
& "$ev/run_parking.ps1"
& "$ev/run_parking.ps1" -Name parking_reproduction
```

1. parking_lot.js 为 JEV 独立构建 18 个有线车位和路缘。parking_sim.mjs 用六相机、128 线 LiDAR 和 CAN 采样，手动模式每 0.2 秒执行一次控制，仿真物理步为 0.05 秒。路缘只参与渲染与测距。现有道路场景没有改动。
2. 任务指定进入泊车模式和前进或倒车。parking_policy.py 从起始 RGB 反投影提取两条白线，结合点云和 FusionNet 预测占据筛选空位。目标位置只在起步时检测一次。控制器根据 CAN 推算位移和朝向，跟踪平滑的横向过渡曲线，持续检查当前运动方向上的障碍。触发障碍停车后保持制动。未训练新的模型。方向以外没有输入车位中心、车位编号、世界坐标、参与者真值或未来轨迹。
3. parking_view.py 在 1.6 秒内从 10° 追尾视角过渡到 90° 俯视，车头朝上。拒绝泊车时保留通道视野。使用同一次共享编码，parking_memory.py 在里程计坐标下融合已观测的相邻车位静止车身，最多保留 48 份有效观测。车位盲区白线按检测间距延续。自车网格和离地 35 厘米的蓝条仅最后叠加。车顶、路缘及远处车位线仍有错色和缺口，未观测的补全结果不用于判断是否可以通行。
4. parking_run.py 预先保存关键文件摘要与种子，先保存预测再渲染同机位无自车真值。parking_report.py 检查控制回执、摘要和 640×360 图片，仅读取无 HUD 的预测计算 L1。test_parking_report.mjs 逐帧验证图片和导航。结果在 DataRoot/shared-rv/parking/test2，查看 index.html、parking.mp4 和 summary.json。初版 test1 已用于发现拒停取景问题，未合并计入新一轮。
5. 入库要求车身包围框在车位内，横向偏差小于 30 厘米、纵向小于 40 厘米、航向小于 5°，控制状态为 parked。占位要求拒停并且净位移小于 2 厘米。横穿要求已起步、净位移超过 30 厘米且进入障碍停车状态。所有测试必须最终车速低于 0.01 m/s 且没有仿真碰撞。车位余量只适用于完成入库的两段。
6. test2 的 528611、528614 前进和倒车入库横向误差为 1.78 和 1.40 厘米。528616 被占车位没有起步。528619 起步后遇到横穿车辆，第 12 帧制动，第 14 帧停住。这是新参数的同类白天仿真，只验证小横向偏移、近似平行车位方向的起步状态。未覆盖沿通道找位、转 90° 倒入、侧方停车、动态行人、夜间或实车。
7. parking_bench.py 在两条入库录像上各预热 4 帧，含读图、编码、控制、RV 和显示回传，不含仿真生成传感器与视频编码。bench.json 为连续回放。加 --paced 按 5 Hz 固定到达时间回放，不跳帧，paced.json 包括排队时间。RTX 4090 上连续回放 75/75 帧在 200 ms 内，定时送帧下控制计算 75/75 次按时完成，含排队的显示 68/75 次按时，P95 为 218 ms。闭环脚本仍串行等待画面后才推进物理时钟，控制计算的时间不等于指令已按时送达。仿真并行时两段入库的计算 P95 分别约 245 和 241 ms，未计仿真采集。当前结果不表示实时闭环已达标。


## 沿通道找位、90° 倒车入库和双侧周车补全

本节使用同一套 CUDA 权重、JEV 及传感器配置。仿真在独立场地内运行。启动脚本不会改写已有结果目录中的传感器记录，已完成的目录会复核并生成对比页。

```powershell
$ev = "./capstone/reality-view/evaluation"
& "$ev/run_aisle.ps1"
# 新建输出目录，复跑相同种子
& "$ev/run_aisle.ps1" -Name aisle_repeat
```

- aisle_lot.js 和 aisle_sim.mjs 搭建两排各四格垂直车位，左侧或右侧有一个空位，另有一组全满。改变车位宽度、深度、行驶通道宽度、车辆排列和空位位置。只在场地生成与计分端使用种子、真值位置和几何尺寸。一次场景的全局姿态保存在 audit.json，仅用于核对仿真回执。停车位按车身包围框和相对车位的最终姿态评分，路缘未参与碰撞物理。
- aisle_policy.py 不接收场景名、目标侧或车位编号。沿直通道搜索最多 15 米，通过车载 RGB 环视反投影检测车位线，检查 LiDAR 和 FusionNet 占据，再要求空位深处存在地面回波。只有连续三个候选在同侧且中心相差小于 22 厘米才确认。CAN 速度、横摆角速度和时间用于里程推算。自车继续驶向换挡点，停住后反向跟踪半径 3.65 米的四分之一圆与直线，持续检查近距离障碍。用于交通控制的是传感器和共享编码结果。俯视图补全、真值和最终 HUD 不作为驾驶输入。
- aisle_view.py 在找位时同时积累左右两排检测到的白线、低矮路缘回波与车身点簇。按里程计对齐到地面坐标，关联到相邻白线间的车位。用 parking_memory.py 的静止车辆记忆保留短时遮挡的车辆，按实测包围范围和高度分布补全三维车身，估计车漆。车位线只向有持续车体观测的相邻位置延伸，不用左右对称假设补出一排空位。不可见车顶及车窗仍属估计。
- aisle_contact.py 估算后视镜与轮胎内侧的钣金宽度，保留靠近传感器一端的锚点，按面法线调节亮度。将拟合车身投回地面生成接触阴影，沿轮廓轻度抗锯齿。阴影为显示近似。原始 RV 不含自车和意图条，显示层沿用最后叠加的真实 SUV 网格及离地 35 厘米的蓝条。没有新增训练、蒸馏或 Painter。
- aisle_release.py 在仿真前固定三组种子及文件摘要。运行中先保留每次查询的输出摘要，再在抽查帧生成同机位无自车真值。aisle_report.py 使用相同输入、姿态和规划重放 parking_view.py 旧版，每步校验控制指令和检测结果。比较两种无自车画面的归一化 RGB 绝对误差，按像素加权，车辆边缘为仿真可见车辆掩码的 5×5 形态梯度，含内外侧像素。轮廓误差同时受车身形状、颜色与阴影影响，不能等同几何精度。aisle_review.py 复核换挡前停止、转角和控制回执。停车精度门槛沿用上一节，全满场景要求搜索超过 5 米、从未选位、未倒车、最终停稳且未碰撞。
- 输出目录为 DataRoot/shared-rv/aisle/holdout3。index.html 可逐帧对照四张原尺寸画面，parking.mp4 按仿真时间以 5 Hz 播放。summary.json 含每帧评分和运行中耗时，motion.json 记录换挡和转角。几何相近的白天合成场地只能说明这些测试点的表现。当前程序假设两排平行规则车位与通道方向已对齐，仍使用人工几何先验和固定搜索距离。尚未验证窄通道多次调整、坡面、车位内行人、夜间或实车。

### 开发与独立复测的区分

- dev1/right 的第 50 帧对应反馈截图。aisle_replay.py 和 aisle_ab.py 固定原有传感器、选位和控制，用于隔离显示变化。aisle_review.py --clip 输出 contact/comparison.mp4。开发录像独立保留，以下命令要求本机已有 dev1/right。

```powershell
$py = "$env:LOCALAPPDATA/Programs/Python/Python312/python.exe"
& $py -B "$ev/aisle_replay.py"
& $py -B "$ev/aisle_ab.py"
& $py -B "$ev/aisle_review.py" --clip
```

- holdout1 首组漏检左侧空位，后续采集中断。检查发现远处独立亮点导致深度高估，改为只测量最长连续线段，允许少量投影间断。holdout2 用三组新种子复测，三组通过，但车辆边缘误差上升 16.3%，此批随后用于开发接触阴影和边缘修正。独立结果只报告后续 holdout3。

### holdout3 实测结果

- 左侧 549701、右侧 549714 分别转动 90.25°、−90.24°，横向偏差 3.04、3.33 厘米，纵向偏差 0.37、3.61 厘米。全满 549723 搜索 14.94 米，未倒车。三次均停稳，无仿真碰撞，核对 191 条已执行控制。两次入库换挡前均已停车。
- 194 帧、28 组抽样对照、112 张 640×360 原图均通过校验。全图 L1 由 0.05423 降至 0.04163，周车可见区域由 0.18435 降至 0.16025，边缘由 0.14163 降至 0.13604。边缘仍有 9 组变差。统计包含切镜过程，单独的 90° 俯视结果见 summary.json 的 changes.overhead。仍有车顶颜色和车头朝向错误，路缘与车门附近残留投影毛刺。
- 含共享编码、规划和 RV 的计算中位数为 225 至 233 毫秒，P95 为 352 至 422 毫秒。仿真逐步等待推理，未计入仿真传感器生成和 PNG 保存。不代表稳定实时 5 Hz。
