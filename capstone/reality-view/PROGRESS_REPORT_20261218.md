# Reality View 项目进度报告（截至 2026-12-18）

> 后续实验见 [2026-12-27 更新](PROGRESS_REPORT_20261227.md)。已复查 8 帧自车轮廓，发现原训练集有 4 个窗口遮挡超限。新报告包含清洁筛选、门控与直接残差对照、旋转视角连续 8 帧评测。下文保留当时记录。

> 工作区：`D:/brilliant`　项目：`capstone/reality-view`　分支：`codex/reality-view-fsd-camera`
> 上一实验提交：`b60a1de7`（8帧31M条件MeanFlow代理），远端已推送；未合并 main，未创建 PR。
> 本文是“当前总进度一页读完”的综合报告：包含所有主线的尝试、结果、已否决路线、当前卡点、下一步准入条件。细节证据仍在各专项 REPORT，本文给出入口。

---

## 0. 当前一句话结论

**目前已经拥有：** 可因果运行的 RGB+LiDAR+CAN 高斯重建器；按 FSD 屏幕照拟合并经过数值校验的目标视角仿真真值；严格的“自车完整轮廓遮挡”审计；冻结高斯重建在不同视角上的量化基线；以及一个已经真实训练过的 **8帧、31M 参数条件 MeanFlow 代理**。

**还没达到：** 高斯重建还远未稳定到可以放大训练 1B 流式生成器。最新代理在 4 个 held-out 锚点（32 帧）上把平均 L1 从 Gaussian coarse 的 **0.0950 降到 0.0864（−9.0%）**，24/32 帧改善、3/4 锚点全部 8 帧改善；但最简单的 `tr-10206-town f17` 反而从 0.0640 变差到 0.0686（8/8 帧变差），且生成图仍很糊。**“稳定超过 Gaussian 条件”严格门禁未通过，不应直接放大到 1B。**

**当前优先级：** 修生成器的保守/残差门控（不能把已经好的高斯粗图抹坏）→ 补清洁旋转视角的连续 8 帧真值 → 做多观测静态记忆/动态分离 → 再放大模型与做长自回归。

---

## 1. 任务、约束与口径变化

### 1.1 任务

用车载六路环视 RGB（480×288）、128 线 LiDAR（测距图）、CAN 和标定，建立可交互改视角的 Reality View 重建：先得到 3D 高斯/场景表示，再让生成器补全未观测表面与时序，最终目标是短时窗、自回归、少步条件 MeanFlow（Tesla 公开说法中车端约 1B；本项目暂以代理验证）。

### 1.2 约束和关键澄清（按用户纠正后的最新口径）

1. **高斯构建的输入只能来自车载传感器与已给标定/检测，不用仿真真值图或外部预训练视觉模型补几何/外观。** 生成器也不得读未来 RGB；未来帧只在损失/评分时出现。
2. **本项目有自己的目标视角仿真真值，可以用于目标视角训练和验收**（用户后澄清）。这与 mini-reality-view/FSD 没有公开尾追真值不同，是我们的优势。仿真器仍只当世界与传感器；不把真值图喂进重建/生成推理。
3. **FSD 的默认尾追只是 yaw=0 锚点，不是全部。** 第二张截图显示可绕车拖动；训练/验收须面向视角族。当前固定轨道只是一组验证机位，不是 Tesla 官方轨道。
4. **真值与高斯重建都不允许被建筑/杆/前车遮挡自车。** 只看“自车有像素”不够，必须完整轮廓可见。被遮的旧“有效”帧已作废。
5. **自车不是传感器重建出来的**：查看图里的自车是已知资产（sim 的模型）做显示合成，mask 用 `truth-with-ego` 减 `truth` 的 code5；指标仍按不含自车真值。
6. **目标机位是拟合/近似**：不是 Tesla 官方标定。原 `chase.camera()` 的 17.74m、9.94m、22.1°、f=369 只作 legacy 复现。

### 1.3 当前最终默认机位 `fsd_chase_fit_v2`

| 参数 | 最终值 |
|---|---:|
| 自车后距 | 17.74 m |
| 离地高度 | 5.53 m |
| 光轴下俯 | 10.0° |
| 640×360 焦距 | 482 px（fovY≈40.96°, HFOV≈67.16°） |
| 地平线 | 约 190/720=26.4% |
| 自车 bbox@640×360 | x297–346, y196–252，中心(321.5,224)，640→720 等效中心(643,448)、高约112px |
| 拟合依据 | 用户 FSD 实拍屏经透视校正到1280×720；联合对齐自车bbox位置/高度、车道/水岸线消失点(≈640,190) |
| 分辨/误差 | truth 机位 pose 误差≤4.97e-8，内参≤5.7e-14；源相机回放最大L1≈0.000746 |

先前的两个对照机位 **已被否决，仅留审计**：legacy 17.74m/9.94m/22.1°/f369 更俯视；中午 `fsd_low_v1`（7.5m后/2.4m高/8°下俯/HFOV60°/f554）只看地平线选错，自车 bbox 高约322px（参考约112），过大过下，已标记 REJECTED。

---

## 2. 所有主要尝试、结果与判定

> 判定标记：✅ 可复现且有效；⚠️ 部分有效/仅诊断；❌ 判负或明确不够；🚫 已否决/不可用。

### 2.1 2026-12-11 以前的旧路线（简要，完整细节见 STATUS 历史段）

| 尝试 | 结果 | 判定 |
|---|---|---|
| 自动标注 v5→v7、几何优先跟踪、多轮类别修复 | 逐步修好摩托车/行人错类、停车航向翻转、断裂轨迹；覆盖 35 种车辆的多车型采集；仍有个别错类/长车中心误差 | ⚠️ 数据可用性提升，不等于重建画质达标 |
| 共享高斯教师/ANNA/局部续训/外观与雷达表面约束 | 某些留出视角/类别改善（如 ANNA、局部车色、位置损失），但普遍存在重影、模糊、行人/摩托薄结构缺失；没有通过用户“普遍画质”验收 | ⚠️/❌ 未替换默认 |
| AnySplat 官方预训练→共享 LoRA v1–v5 | 官方结果可运行；LoRA 多阶段在车辆/姿态上退化，自动触发质量保护停止，最佳往往仍是阶段0；未获稳定跨片段、普遍提升 | ❌ 未采用 |
| 高俯角白斑/墙面彩斑/涂抹根因与各种修剪、mask、重置、频率门 P0-A | 根因反查到贴地/无支撑静态高斯、置信度只量观测不量外观、low-angle训练外推；裁剪/惩罚/降权等要么负结果要么只能止损；P0-A 视觉盲评判负 | ❌/⚠️ 根因清楚，方案无效 |
| ReSplat、DepthSplat、SHARP 官方权重63组零样本 | SHARP 六路合并道路/部分车辆较可用；三者仍有大洞/表面冲突，未达默认尾追产品要求 | ⚠️ 参考，未采用 |
| Open Reality View 官方数据319帧复现；本地数据适配；dashsplat组件 | 官方 AV2 原始配置319帧跑通（~0.49Hz，CUDA峰值16.31GB，约11min）；本地适配受位姿/深度/动态提议/白雾影响；修正位姿后城镇 PSNR 13.69→14.27、排队12.94→13.54但仍白雾；dashsplat只跑到组件，不是完整对比 | ⚠️ 官方复现成功，本地不可用 |
| CARTOON 适配（物体方向连续、碎片合并、RGB补远面） | 城镇建筑L1约0.4234→0.2553；车辆几乎不变；仍有浮空墙片、缺墙、白雾 | ⚠️ 诊断价值，未采用 |
| 旧学生 DiT/多视角伪真值蒸馏、GS高俯角RGB当target | 反复出现老师错误被学生固化；删orbit target是任务定义错误，已撤销；高俯角欠定仍是根本矛盾 | ❌ 未走通，转向因果视频路线 |

**旧路线核心教训**：仿真高俯角 RGB 老师本身在“没真正观测到的地方”会补错；把错误逐像素蒸馏只会放大。旧 STATUS 很长（约8万字），本文不重复其每条负结果；其冻结证据目录仍在 `out/check/...`。

### 2.2 2026-12-11：因果 RGB+ANNA 与 4帧像素 MeanFlow

- 新建因果数据管线：仅前缀 CAN/检测/过去RGB/当前5路（留出相机只算loss）+当前LiDAR；共享 `Reconstructor`约806,526参数，四帧像素 `Painter`948,803参数、320×192、原生5/10Hz。全442窗口因果隔离检查通过。
- 原任务跑到22,813步；发现生成端点条件失配：真实相机视角下一步MeanFlow误差0.0612反而大于几何粗图0.0392；八步0.0762更差；尾追历史重投影覆盖率仅6.7–11.4%。原因是训练随机时间、尾追缺覆盖但用σ=.5噪声、绝对相机位姿FiLM等。
- 实施 `geometry_view_condition`、覆盖丢弃增强、`endpoint_loss`（1-NFE端点监督 +0.1 MeanFlow正则）后，500步纠偏：222个真实相机任务完整RGB误差0.06544→0.05150（−21.3%），边缘−38.2%，尾追换种子差异−77.7%；但仍未整体优于几何粗图（0.05150 vs 0.04051），车辆条纹/几何破碎没解决。
- 最终 `reality-causal-endpoint-v2-20261211/latest.pt` step27,187是此后所有冻结诊断/生成实验的父权重。**到此时都没有证明默认尾追生成优于高斯。**
- 4帧旧生成器从未在最终目标视角的8帧真实配对训练上验证；本次31M代理重新随机训练，不继承旧 painter。

### 2.3 同机位真值建好之后：生成器仍不如高斯

`reality-3d-truth-20261211` 用同机位、同时刻、同色彩管线的仿真3D真值评估旧生成器：

| 场景 | 最终生成 PSNR/SSIM | Gaussian粗图 PSNR/SSIM |
|---|---:|---:|
| 普通道路验证 | 18.30 dB / 0.540 | 18.36 dB / 0.669 |
| 红灯队列诊断 | 14.90 dB / 0.432 | 14.92 dB / 0.561 |

最终生成比500步更平滑、SSIM更高，但PSNR没有改善，结构/RGB仍不及粗图：轮廓模糊、尺寸偏、车体遮挡错误。高生成步数不是解药。**真实相机视角的改善不能充当尾追还原达标依据。**

### 2.4 拖影归因、可观测性与静态表面

**绿色拖影归因**（`reality-attribution`）：地面从车身颜色中错误采样，车身矩形取色权重占拖影区合成权重75.0%。加入“相机到地面点的线段穿过已有车辆框则拒绝”的对照后，队列车辆L1 0.2502→0.2203、城镇0.1448→0.1218，全图仅0.1109→0.1100 / 0.0629→0.0626。只减轻错色，轮廓仍差；未采用为正式修复。

**理想源几何 oracle**（`reality-oracle`，不能当理论上限，只是直投参照）：

- 队列目标车辆表面仅约 **25.3%** 能在历史11张源图匹配到（后方SUV 10.7%，前车近处70%），目标时刻六路也仅23.6%。即使几何完美也缺外观依据。
- 队列建筑59.0%、城镇车辆77.3%、建筑74.2% 有源匹配（按阈值敏感）；说明既丢“看得到的表面”，也缺“看不到的面”的依据。
- 自训模型队列建筑深度通过率仅6.5%，理想高斯97.0%；城镇建筑<0.1% vs74.7%。模型自身重建也严重漏面。

**静态表面替换**（`reality-static`，只读冻结网络、换雷达surfel静态层）：

- 当前仅扫描静态层即明显改善近建筑：队列可匹配建筑深度通过6.5%→90.1%（全可见建筑4.2%→56.0%）；城市验证12.0%→62.5%，小镇13.0%→36.9%，远景小镇0→0.06%。建筑RGB L1队列0.1718→0.1056、城市0.1602→0.1326、小镇0.1758→0.1448。
- 这证明对**当前即可见**的立面做几何处理有效；但车辆L1基本不变（约0.25），屋顶/远楼仍缺，且曾增加验证帧回退风险。未改默认。

**静态历史记忆**（`reality-temporal` legacy、`reality-finalview` 最终视角；冻结高斯+0.12m体素最新静态surfel，无融合/衰减）：

| 最终视角 city（4帧均值） | 原始 | h=74 | town原始 | h=74 |
|---|---:|---:|---:|---:|
| 全图L1 | 0.1045 | **0.0923** | 0.0807 | **0.0798** |
| 地面L1 | 0.1395 | 0.1407（4/4差） | 0.0615 | 0.0707（4/4差） |
| 车辆L1 | 0.2388 | 0.2379 | 0.3366 | 0.3373 |
| 建筑L1 | 0.1445 | **0.0763（−47.2%）** | 0.1727 | **0.1214（−29.7%）** |
| 建筑深度通过 | 8.52% | **34.42%** | 7.69% | **49.12%** |

历史越长建筑越稳，但地面/车辆无保证（city全图4/4改善，town只有2/4；town后锚点约+0.018）。**记忆仍是强建筑候选，但必须解决低质/动态历史点污染，不能继续盲加长度。**

### 2.5 相机拟合与轨道/遮挡审计

- **主视角三次迭代**：legacy(9.94m/22.1°)→`fsd_low_v1`(2.4m/8°,仅按地平线，被否决)→`fsd_chase_fit_v2`（最终）。真值渲染2验证片段×4锚点：city f24/f75、town f17/f75，评分帧city25/28/76/79、town18/21/76/79（后来31M代理扩成每锚点未来8帧）。
- **轨道**：`fsd_orbit_v1` 绕 ego z 旋转整个拟合 rig；yaw ∈{-120,-90,-60,-30,0,+30,+60,+90,+120,+180}，固定后距17.74m/高5.53m/pitch10°/focal482。不是 Tesla 官方轨道。仅 side signs：yaw>0相机在车右侧，<0左侧。
- **固定17.74m轨道有严重视角依赖**：旧“自车可见>0.5%”过滤太松；实际有些“有效”帧建筑/灯杆只遮一半。后来试过把城市yaw+90改r=9m/focal300，仅frame25清楚，**frame28被灯杆遮37%**，该 `clearance_orbit_camera` 试验被否决并从代码删除。城市+30°整段被建筑全遮、town f75 +90/+120几乎全遮。
- **最终严格口径**：`render_ego_probe.mjs` 隐藏所有非自车网格只渲自车得 `ego-full` 完整轮廓；`occlusion=1−|可见自车∩完整轮廓|/|完整轮廓|`，>1%即不清洁。72个非零yaw帧（9个非零yaw × 2片段 × 2锚点 × 每锚点2个评分帧）中 **57清洁、15不通过**；数据 `occlusion.json`，脚本 `orbit_visibility_audit.py`。
- **只用57清洁帧的冻结基线与yaw0**：yaw0均值0.0926；57清洁旋转帧合并 **0.1120（约差21%）**；城市大多数清洁旋转在0.124–0.155，town个别视角0.042–0.069但只2–4帧，样本小。
- **显示自车**：所有图里自车均为 truth 的已知资产合成，不是高斯重建能力；含自车图与指标（无自车truth）分开。
- **注意**：57清洁只是“自车完整轮廓可见”的审计，不等于高斯重建质量好；旋转区域的连续8帧训练真值还没做。

### 2.6 外部零样本 DrivingForward-SF（`reality-drivingforward-20261217`）

- 官方 DrivingForward `5d0a2c7d…` official weights_SF 下载并校验；用自有六路数据、按官方顺序/坐标/标定做纯推理适配，重编官方 diff-gaussian-rasterization CUDA；每帧约0.6s、约1.318M高斯。
- **roundtrip**（把六路高斯回渲到真实源相机）front PSNR≈26.44dB，说明接口/相机/颜色大体闭合，但低于MRV自报nuScenes CAM_FRONT roundtrip30.09。
- **最终视角零样本**：2验证片段8未来帧，全图RGB L1 **0.3838**、PSNR **6.91dB**；MRV式简单剪枝0.3886/6.86dB，更差；背景黑色但满屏黑白拉丝/空洞/错位墙/残破车。被否决 low_v1下L1 0.2448/9.79也仍不可用；高度扫2.4–9.94m同样坏。
- 结论：**接口跑通但零样本新视角外推明显不可用，没当教师、没进生成器、没训练微调**。若继续需在自有数据上微调SF/MF并用最终视角真值验收；目前没做。

### 2.7 8帧、31M参数条件 MeanFlow 代理（最新，`reality-video8-proxy-20261218`）

**目的**：按用户主线，把旧4帧代理扩到8帧，用“冻结高斯条件+目标视角真值”检验生成器能否稳定超过高斯条件。

- 模型：`Painter(width=384)` **30,933,123参数**，随机初始化，无旧权重/VAE/视频先验；输出8帧×96×160，原生5Hz（dt=.2s，1.6s窗）。
- 数据：新渲染 `fsd_chase_fit_v2` yaw0 每锚点未来8帧truth（无自车/无未来自车位姿；轨迹用因果CAN外推，pose误差<1e-7）；7个训练controlled-pass clips×4锚点=28窗224帧（训练clip：10205-town,10206-city,10207-town,10208-city/town,10209-city/town）；held-out验证2 clips×2锚点=4窗32帧（city f24/f75,townf17/f75）；**仅默认yaw0，未覆盖旋转**。
- 条件：冻结 `reality-causal-endpoint-v2` (step27187) 的 `coarse/warp/mask/rays/context/times`；`geometry_view_condition`；没有未来RGB入条件。以 `condition['coarse']` 作为严格比较基线。真值只算loss/分。
- 训练：`endpoint_loss`（MeanFlow JVP正则+1-NFE endpoint RGB/edge/temporal/类权重），AdamW，batch1，1800步（多次余弦warm restart；中途试过按1/coarse^2加权采样，800→1000变差，恢复均匀采样）。3 seed验证。参数量、图像、训练/评估流程、脚本与日志都入分支。

**步1800 held-out（3seed平均；每锚点8帧）**

| 锚点 | Gaussian coarse L1 | 31M生成L1 | Δ生成−Gaussian | 生成胜出帧 |
|---|---:|---:|---:|---:|
| tr-10206-town f17 | 0.06396 | 0.06855 | **+0.00460（差）** | 0/8 |
| tr-10206-town f75 | 0.10033 | 0.08616 | −0.01417 | 8/8 |
| tr-10207-city f24 | 0.10555 | 0.09467 | −0.01089 | 8/8 |
| tr-10207-city f75 | 0.11014 | 0.09640 | −0.01375 | 8/8 |
| **32帧合并** | **0.09500** | **0.08645** | **−0.00855（−9.0%）** | **24/32；3/4锚点全改善** |

- 初始化val L1≈0.2978（warm_start含噪），确已学到东西；seed标准差最大≈0.00031，改善/退化不是seed偶然。
- **但最简单锚点 town f17 全8帧退步**，且画面明显模糊/仍有车影错位；L1的均值改善可能部分来自“把高斯离群像素抹回均值”，不是真正恢复细节。
- **判定：有正向、平均可复现信号，但未通过“稳定超过 Gaussian 条件”门禁，不应直接扩到1B。** 1B、少步多NFE比较、跨块自回归、36Hz都未做；此代理只是默认视角、160×96、1-NFE。
- 可视化：[city f24 改善案例](../../out/check/reality-video8-proxy-20261218/run-31m-v1/images/tr-10207-city-f24.jpg)；[town f17 失败案例](../../out/check/reality-video8-proxy-20261218/run-31m-v1/images/tr-10206-town-f17.jpg)。

---

## 3. 当前卡住的问题（按优先级）

### 卡点1（最高）生成器会抹坏已经很好的 Gaussian 条件，不能“稳定胜出”
- 31M代理在难锚点 −10.9~−14.2、但在容易锚点 +7.2% 变差；3/4锚点/24/32帧胜出，**未达4/4、32/32**。
- 生成图明显比Gaussian糊；L1有利不等于结构/车辆/纹理恢复。模型容易学成“平滑/后退到均值”，在Gaussian本就好的地方过平滑。
- 缺一种不依赖真值的保守机制：不确定性/可信度门控、预测可信修正、残差限幅、局部门控/条件复制。不能拿验证集逐样本调阈值。

### 卡点2 3D几何本身远未做好（不是1B能自动解决）
- 默认 yaw0 冻结Gaussian：city全图L1 0.1045、town0.0807，但车辆L1 0.2388/0.3366、建筑L1 0.1445/0.1727、建筑深度通过仅8.52/7.69%；仍有栅格墙、错遮挡、车体缺面、拖影。
- 历史记忆 h74 把建筑L1降至0.0763/0.1214、深度通过34.42/49.12，但地面变差（city4/4差，town +0.0092），车辆几乎不变。**静态点污染地面/动态**还没解决；先前简单z筛选/门控/只换静态层未根治。
- oracle显示部分目标表面没有任何前缀观测（队列车辆仅25.3%可匹配）；即使Gaussian完美，也有信息论欠定区域，必须靠生成先验/更多数据，不能靠再多高斯参数凭感觉补。

### 卡点3 旋转视角没有可用训练信号/干净真值序列
- 固定17.74m轨道15/72帧有部分遮挡；57清洁帧仅是自车完整可见审计，不表示重建质量好。
- 旋转视角的冻结基线平均0.1120 vs yaw0 .0926（约差21%），且city某些角0.14–0.155；屋顶/墙面在侧视缺面更严重。
- 我们只给默认yaw0渲染了连续8帧训练/验证真值；**57清洁旋转帧只有原2未来帧，没组成8帧 supervised pairs**。生成器/高斯记忆都不能声称已覆盖拖动。
- r9/f300试图“缩半径避开楼”只通过frame25，在frame28被灯杆遮37%，已撤回。其他阻挡可能是动态车、路灯、树，不全是建筑。

### 卡点4 动态主体缺失/差，静态记忆与动态没分开
- 车辆L1远高于其他类别，摩托更少像素且更不稳；恒速CAN外推误差p95=19cm/最大52cm（旧审计），真实转/停时会错位。模型没有可靠的车辆身份/车顶/车轮补全。
- 静态记忆把过去可见表面保留，但也可能保留旧遮挡颜色、动态残影、错位点 → 地面条纹。需要每体素观测次数/法线/时间/遮挡质量融合与动态过滤，目前没做学习式融合。

### 卡点5 数据/分辨率/计算规模不够
- 当前31M代理只用了160×96、batch1、28训练窗/224帧、单一yaw0；全1800步单GPU RTX4090（期间ComfyUI还占过显存；高分辨率/30M JVP需显存管理）。1B根本没训。
- 仅5Hz原生（10Hz部分旧clip）、8帧1.6s；没有36Hz数据、运动模糊/真实高频细节验证。旧小模型只是4帧；旧论文式“训练50k步”没导致尾追质量；要改用有信息的窗口/条件。
- 没有实际自回归：本次只一次输出8帧、前块真值未作为生成历史；没有跨块接缝/漂移/误差累积，1B/少步/Few-step NFEs/长视频尚无证据。

### 卡点6 缺少多视角训练和有效监督的闭环
- `Reconstructor`及视频loss此前只在真实源相机视角有监督（真实目标视角 truth 只用于评估），旋转真值未加入训练；目前31M只yaw0。
- 未来如果要“高斯→生成器”大训练，先得有成对条件与真值、保留清洁筛选；如果继续纯自训，需要补共享编码器/场景特征（FSD式UVE）而非仅有单帧coarse；否则只是借用几何做ControlNet，与FSD整栈不等价。
- 外部backbone替代（Wan等）我们只读了MRV代码和参考，没有本地训练/适配；Wan路线依赖现成1.3B video prior（许可/算力/域差要自评），不属于当前自训主线。

### 卡点7 验证口径/泛化风险
- 目前验证始终是同样的4锚点32帧（city24/75,town17/75），已在前面多轮开发中反复“看过”，不是新鲜盲测；需新held-out clips/frames或多视角真值才可宣称泛化。
- 评估以RGB L1为主，缺完整结构/深度/语义/identity/时序指标；L1会奖励模糊均值。需要结合深度通过、区域/车辆/边缘/时序、人工盲评。
- 目标视角truth是仿真卡通，现实域差/更高保真未测；FSD/MRV没有公开的尾追真值，他们的产品取舍不能当我们的定量证据。

---

## 4. 明确已否决/不该再直接重复的方向

1. ❌ `fsd_low_v1`（7.5m/2.4m/8°/HFOV60°）：仅按地平线选，viewpoint自车过大；保留历史，不再作为默认。
2. ❌ 用固定17.74m圆轨道的“有像素可见>0.5%”当清洁；改为完整ego silhouette≤1%遮挡审计；旧旋转表作废。
3. ❌ r=9m/focal300“缩半径修侧视”：frame28灯杆遮37%，已从 `fsd_views.py` 删除，不再引用r9单帧“成功图”。
4. ❌ 只看平均L1或单seed就宣称生成器胜出：必须4/4锚点+32帧/多seed，且人工可见质量不更差；31M目前未过门。
5. ❌ 用0.5阈值置信度/按高度删除等简单门控来洗历史点；过去多轮失败，新融合需多观测/法线/时间/动态证据。
6. ❌ 把真值/自车资产/未来RGB喂进推理；自车仅显示合成，指标无自车，目标真值只进loss/评价。
7. ❌ 把高俯角/难视角整个删掉解决欠定；视角是目标本身；应补信息/先验/生成模型，不是逃避。
8. ⚠️ DrivingForward官方zero-shot直接当教师：最终视角L1 .3838/PSNR6.91，差一个数量级；需微调后才谈。
9. ⚠️ Wan等外部视频先验不是唯一路线；不用它意味着自训条件MeanFlow/潜空间模型，但不要从零1B直接赌。

---

## 5. 下一步工作与“可放大到1B”的准入条件

### 5.1 马上做（下一轮代理）
1. **保守残差/门控**：让生成器只在可信处做修正、对已经低误差的Gaussian自动保持/退回；从训练数据可观测的confidence、mask覆盖、预测残差/不确定性学习门控，不在验证集逐样本调参。目标：至少4/4锚点32/32帧3seed都≤Gaussian且均值继续改善；不能只优化平均。
2. **增强细节与分辨率**：160×96太糊；试更高分辨率/更有效self-trained tokenizer或条件架构，监测显存；修好门控后复验。
3. **自回归**：训练/推理改为“上一块生成结果加噪→下一块”的8帧块；测接缝、身份、亮度、误差累积，再谈流式。
4. **更多真值**：给清洁旋转视角/新 clips 渲染连续8帧真值，把虚拟视角监督接入高斯/生成器训练；增加fresh held-out。

### 5.2 高斯教师的“可训练水平”
- 先通过 **视觉/遮挡清洁**：每个训练/验收帧 occlusion≤1%，不使用被遮帧；同时记录无自车truth和含自车display两套。
- 建议预注册的门（暂定，需小proxy校准，不得事后按结果改）：默认/清洁全图L1相对现在明显降（约≤0.07/0.06）；旋转清洁均值≤0.09、最差有效视角不崩；地面不被memory弄差；建筑深度通过≥60%、车辆轮廓/identity稳定。**硬标准是 proxy 能稳定改善且不把好条件抹坏，不是高斯PSNR孤立数字。**
- 目前31M代理离稳定门还差一个锚点的全部8帧；先修它，不要同时开1B大训。

### 5.3 1B路线
- 真正开始1B前：4/4锚点+多视角+多seed的proxy胜出；有足够配对数据、冻结高斯条件、上下文/时间预算和显存预算；自回归长rollout通过。
- 1B架构取向：暂以自训条件MeanFlow（共享场景编码器+条件生成器、少步、上一块加噪）为主；也可探索外部视频骨干/Wan作为上界参考，但需显式说明依赖/许可/域差，不能把MRV的Wan LoRA成绩当我们自己的。

---

## 6. 证据与复现索引（按最新到较早）

| 主题 | 报告 | 关键数据/代码 |
|---|---|---|
| 8帧31M代理 | [reality-video8-proxy-20261218/REPORT.md](../../out/check/reality-video8-proxy-20261218/REPORT.md) | [evidence/summary.json](../../out/check/reality-video8-proxy-20261218/evidence/summary.json), [best指标](../../out/check/reality-video8-proxy-20261218/run-31m-v1/best.json), [训练日志](../../out/check/reality-video8-proxy-20261218/run-31m-v1/train_log.jsonl), [4张图板](../../out/check/reality-video8-proxy-20261218/run-31m-v1/images)；checkpoint本地 `run-31m-v1/best.pt` 371MB未入git，SHA256在summary |
| 遮挡审计 | [reality-orbit-20261217/REPORT.md](../../out/check/reality-orbit-20261217/REPORT.md) §7 | [occlusion.json](../../out/check/reality-orbit-20261217/occlusion.json), [orbit_visibility_audit.py](../../capstone/reality-view/evaluation/orbit_visibility_audit.py), [render_ego_probe.mjs](../../capstone/reality-view/evaluation/render_ego_probe.mjs) |
| 被否决r9试验 | [reality-orbit-clear-20261217/REPORT.md](../../out/check/reality-orbit-clear-20261217/REPORT.md) | `fsd_views.py`已删除该函数 |
| 轨道/含自车 | [reality-orbit-20261217/REPORT.md](../../out/check/reality-orbit-20261217/REPORT.md) | [compose_ego_overlay.py](../../capstone/reality-view/evaluation/compose_ego_overlay.py), [fsd_views.py](../../capstone/reality-view/unified/fsd_views.py) |
| 最终视角基线+memory | [reality-finalview-20261217/REPORT.md](../../out/check/reality-finalview-20261217/REPORT.md) | [summary.json](../../out/check/reality-finalview-20261217/summary.json) |
| 相机拟合 | [reality-fsdchase-20261217/REPORT.md](../../out/check/reality-fsdchase-20261217/REPORT.md) | [fsd_chase.py](../../capstone/reality-view/unified/fsd_chase.py), [fsd_chase_fit_v2.json](../../capstone/reality-view/fsd_chase_fit_v2.json) |
| DrivingForward零样本 | [reality-drivingforward-20261217/REPORT.md](../../out/check/reality-drivingforward-20261217/REPORT.md) | `evaluation/drivingforward_*.py`, `out/check/.../view-sweep/` |
| 被否决低视角 | [reality-fsdview-20261217/REPORT.md](../../out/check/reality-fsdview-20261217/REPORT.md) | `fsd_view.py` 保留历史 |
| 历史静态记忆(legacy) | [reality-temporal-20261213/REPORT.md](../../out/check/reality-temporal-20261213/REPORT.md) | `evaluation/temporal_static.py`, `static_surfels.py` |
| 理想几何/oracle | [reality-oracle-20261213/REPORT.md](../../out/check/reality-oracle-20261213/REPORT.md) | `out/check/reality-oracle-20261213/index.html` |
| 静态表面替换 | [reality-static-20261213/REPORT.md](../../out/check/reality-static-20261213/REPORT.md) | `out/check/reality-static-20261213/` |
| 拖影归因 | [reality-attribution-20261213/REPORT.md](../../out/check/reality-attribution-20261213/REPORT.md) | `weights.json`, `trace_ownership.py` |
| 同机位3D真值 | [reality-3d-truth-20261211/REPORT.md](../../out/check/reality-3d-truth-20261211/REPORT.md) | `export_chase.py`, `render_reference.mjs`, `score_chase.py` |
| 旧因果4帧与端点纠偏 | [causal-reality-20261211/REPORT.md](../../out/check/causal-reality-20261211/REPORT.md), [ENDPOINT_REVIEW.md](../../out/check/causal-reality-20261211/ENDPOINT_REVIEW.md) | `unified/{cfg,train_causal_scene}.py`, `causal_video.py`；旧checkpoint `C:/Users/doggi/.codex/data/reality-causal-endpoint-v2-20261211/latest.pt` |
| 开源模型/适配 | [OPEN_SOURCE_TRIAL_20261211.md](OPEN_SOURCE_TRIAL_20261211.md), [OPEN_SOURCE_REVIEW_20261211.md](OPEN_SOURCE_REVIEW_20261211.md), [CARTOON_ADAPTATION_20261212.md](CARTOON_ADAPTATION_20261212.md), [sota-splats报告](../../out/check/sota-splats-20261211/REPORT.md) | 详见对应目录 |
| 更早的历史总账（2026-12-05至12-10） | [STATUS.md](STATUS.md)全文（约8万字） | 自动标注/AnySplat/ANNA/高俯角根因所有旧负结果均保留，不在本文重复|

### 最新可复现命令（31M代理）
```powershell
$py='C:\Users\doggi\AppData\Local\Programs\Python\Python312\python.exe'
# 1) 启动仿真服务（_audit/jev 下）
node node_modules/vite/bin/vite.js --port 5189 --host 127.0.0.1
# 2) 生成8帧目标视角真值（train含28锚点；validation 4锚点）
& $py -u -B capstone/reality-view/evaluation/render_clean8_truth.py --set train --out out/check/reality-video8-proxy-20261218/truth --reuse
& $py -u -B capstone/reality-view/evaluation/render_clean8_truth.py --set validation --out out/check/reality-video8-proxy-20261218/truth --reuse
# 3) 冻结Gaussian条件缓存
& $py -u -B capstone/reality-view/evaluation/build_clean8_cache.py --truth out/check/reality-video8-proxy-20261218/truth --out out/check/reality-video8-proxy-20261218/cache-train --split train --reuse
& $py -u -B capstone/reality-view/evaluation/build_clean8_cache.py --truth out/check/reality-video8-proxy-20261218/truth --out out/check/reality-video8-proxy-20261218/cache-validation --split validation --reuse
# 4) 训练/继续（history warm restart细节见report；最终best在step1800）
& $py -u -B capstone/reality-view/evaluation/train_clean8_proxy.py --train-cache out/check/reality-video8-proxy-20261218/cache-train --val-cache out/check/reality-video8-proxy-20261218/cache-validation --out out/check/reality-video8-proxy-20261218/run-31m-v1 --width 384 --steps 1800 --eval-every 25 --resume
# 5) 出对比图
& $py -u -B capstone/reality-view/evaluation/visualize_clean8_proxy.py --run out/check/reality-video8-proxy-20261218/run-31m-v1 --val-cache out/check/reality-video8-proxy-20261218/cache-validation --out out/check/reality-video8-proxy-20261218/run-31m-v1/images
```

注：第4步代码的 `--resume` 当前为warm-restart（保留权重/Adam、重置余弦和学习率）；具体每次step/学习率/采样权变化及中间失败结果见 `run-31m-v1/train_log.jsonl`、`experiment.json` 与31M报告。缓存/truth约1.4GB、checkpoint约371MB只在本地out，未入git；git中保留精简数字、图板、日志和复现脚本。

---

**总判定：** 研究基础设施与评估口径已基本立住；**高斯质量和条件生成器都还处于“有信号、未稳定”的阶段。** 下一阶段的唯一合理方向是把31M代理的易锚点退化修掉、把多视角/记忆/动态三块补齐，再谈1B大训。
