# Reality View 开源实现与可复用方法核查

核查日期：2026-12-11。读取项目README、部分实现与实验记录，并核对公开权重链接。没有安装或运行这些模型；下文速度/显存均为作者报告，尚非本机实测。搜索摘要存在过期信息，以下以当前仓库为准。

## 最相关的项目

| 项目 | 可借鉴的实现 | 对本项目的限制 |
|---|---|---|
| [Open Reality View](https://github.com/niconielsen32/open-reality-view) | 因果流式高斯地图、静态/动态记忆、天空/远景全景、运动感知历史重投影、Difix修复 | 目前依赖LiDAR和数据集真值框，车辆补面含通用车壳。完整模式作者报告约0.2fps；不是实时共享生成网络。代码PolyForm Noncommercial，不能按MIT模块直接搬进项目 |
| [dashsplat](https://github.com/R44VC0RP/dashsplat) | 真实六路行车录像、道路照片图集、动态跟踪、Difix-ref、观测/生成像素分类 | 单车单次录像的离线工程，默认车辆含替代模型；生成层只覆盖有限尾追机位。`pipeline/genfill/README.md`记载后续照片引用，不能原样称作在线因果。代码Apache-2.0，第三方权重另有许可 |
| [NVIDIA Fixer](https://github.com/nv-tlabs/Fixer) / [公开权重](https://huggingface.co/nvidia/Fixer) | 官方0.6B模型，一步修复高斯/NeRF视图的缺口、噪声和模糊；有推理及训练代码 | 图像修复不能证明几何正确，也没有自动保证动态主体与车道不变。官方主要提供Linux/Cosmos容器路径；按NVIDIA Open Model License使用 |
| [Difix3D+](https://github.com/nv-tlabs/Difix3D) | 官方CVPR2025实现；`nvidia/difix`及`nvidia/difix_ref`可直接推理，后者接一张真实参考图 | 适合作冻结修复对照；原模型/代码许可与较新的Fixer不同，不应混称同一许可。参考图只能来自截至当前的输入 |
| [AnyView-DVS](https://github.com/TRI-ML/AnyView-DVS) | TRI官方ECCV2026动态视频新视角模型，直接输入视频和相机轨迹，有预训练权重与大位移基准 | 单输入视频到单目标视频，常规整段推理不是已证明的实时因果系统。作者报告推理约7GB、默认微调68GB。代码CC BY-NC 4.0；权重按Cosmos模型许可 |
| [DriveStudio / OmniRe](https://github.com/ziyc/drivestudio) | ICLR2025官方实现，静态背景、刚体车辆、可变形主体分开；相机/框优化和天空模块完整 | 主要按场景优化，不能当作已跨片段共享的前馈模型。适合离线质量参照、模块参考；不能违背本项目“不逐段从零拟合”的目标 |
| [StreetCrafter](https://github.com/zju3dv/street_crafter) | CVPR2025官方方法：RGB参考、LiDAR像素条件、视频扩散，蒸馏到动态GS；独立天空cubemap/远球层 | 作者测试80GB卡；不是24GB显存上已验证的现成替换。生成新视角也可能改变标线/车辆，仍需真值检查 |

## 直接对应远景和天空问题的代码

- [SkyPanorama](https://github.com/niconielsen32/open-reality-view/blob/main/rv/compose/sky_panorama.py)：按世界方向积累过去相机RGB，不把天空放进有限米数的近场体积；另外保留近地平线远景带，避免远处深色建筑污染天空颜色。`el_min_deg < 0`启用远景带，`far_m`区分远处内容。未知方向仍有程序化回退，不应称全都实测。
- [ground_fill](https://github.com/niconielsen32/open-reality-view/blob/main/rv/compose/fill.py)：区分朝地面的缺口与远处遮挡缺口；push-pull是颜色补洞，不能算几何重建。该路径可能抹掉小物体，不能直接覆盖交通主体。
- [TemporalStabilizer](https://github.com/niconielsen32/open-reality-view/blob/main/rv/compose/temporal_stab.py)：上一帧最终输出按深度、相机位姿及车辆运动重投影，深度一致才复用，遮挡露出区域刷新；区别于目前只用历史真实RGB热启动。
- [DriveStudio SkyModel / EnvLight](https://github.com/ziyc/drivestudio/blob/main/models/modules.py)：方向编码MLP天空与可学习cubemap，MIT代码。其场景专属外观嵌入不能直接冒充跨片段共享先验。
- [StreetCrafter天空说明](https://github.com/zju3dv/street_crafter#sky-model)：默认cubemap；天空掩码不准确时会产生电线等伪影，可选远球高斯。它也记录过背景误设为黑色的问题。

这些实现说明：近场几何、方向远景/天空、最终像素生成可以分开表示。没有黑洞可由全景、颜色补洞或生成先验实现，不代表每个远处像素都有准确3D。

## 权重和硬件核对

- Fixer官方HF文件列表存在`pretrained/pretrained_fixer.pkl`，约4.05GB，HTTP200。模型卡为Cosmos-Predict-0.6B，输入/输出576×1024。官方报告L40约87.8ms；不能套成4090实测。其PSNR改善可能很小，必须同时查结构与主体误差。[模型卡](https://huggingface.co/nvidia/Fixer)、[官方用法](https://developer.nvidia.com/blog/how-to-enhance-3d-gaussian-reconstruction-quality-for-simulation/)。
- AnyView公开主权重HTTP HEAD返回200，大小约3.95GB；另需约508MB视频tokenizer。README报告41帧/576网格推理约7GB、默认35步，因而适合在24GB卡上先验证推理，不宜承诺实时或直接全量微调。它不是AnySplat，而是动态视频生成模型。
- [ViewNeXt](https://github.com/phai-lab/ViewNext)当前README已写明12月4日发布推理代码和权重，HF确有普通/六步权重；旧搜索摘要的“coming soon”已过时。但其基础MiniMax-H3及默认768px推理作者报告74–76GiB，当前4090不适合直接照默认跑。
- [StreetNVS](https://github.com/StreetNVS/StreetNVS)有公开权重，条件设计很符合RGB+稀疏LiDAR+标定；默认81帧示例建议至少64GB显存。需要单独验证降帧/卸载，不能承诺24GB直接可跑。dashsplat作者也记录过标线移动失败，论文演示不能替代本项目验收。
- [WorldSplat](https://github.com/xiaomi-research/worldsplat)有代码，但当前README的专用检查点表仍是`Coming soon`，与上方“已发布”文字矛盾；不能把通用VAE/T5下载链接当成完整WorldSplat主权重。训练报告使用32张H20，当前不列作优先复现。
- [open-tesla-reality-view](https://github.com/jchacker5/open-tesla-reality-view)是静态离线重建，移动车辆/行人被遮罩或拖影；不满足本项目交通主体优先目标。

## 对当前项目的建议

1. **先修表示范围**：保留共享RGB+ANNA骨干与近场几何。用天空方向图和独立远景带替代目前低阶颜色背景；只从当前/过去RGB更新，排除移动主体，保留“观测/推断”掩码。可借鉴算法独立实现，或采用兼容许可代码。
2. **用冻结模型建立修复上限**：同一高斯输出分别走原图、自研生成器、Fixer和Difix-ref。参考图只用既有输入，3D真值只评估。比较车道/主体位置、尺寸、边缘及时间闪烁；漂亮但结构变差的结果不采用。此步骤是对照，不代表自动替换从头训练模型。
3. **动态大机位对照**：AnyView只给截至锚点的历史视频，先评估对应最后时刻的尾追输出。其整段双向处理不能直接当实时因果输出；也不能用未来参考视频评估当前帧后宣称没有偷看未来。
4. **再接真正的生成历史**：按深度/轨迹重投影上一批生成结果，训练与实际滚动推理一致；不能用真实历史目标图替代生成历史并把指标称作长期自回归效果。
5. **继续同视角3D验收**：沿用[已完成的同机位对照](../../out/check/reality-3d-truth-20261211/REPORT.md)。不使用真值框、原始3D车辆网格替换主体后，再宣称重建模型学会了车辆。

现有研究足够支持这些结构；尚无本次核查证据证明某个仓库可开箱达到Tesla的实时、全车型、任意高俯角效果。没有必要再只靠增加当前训练步数寻找答案。

## 核查版本

- Open Reality View：`80a0db0812f22ba6ab5bfdb43d74a93427f7ce4b`。
- dashsplat：`56c652ff96df4667009f3e7e2bb30985e1963c2f`。
- DriveStudio：`e59bda4fa681f829dbb1d65f0de582b0f633c450`。
- AnyView-DVS：`11b7189e81087017265a72777a409896ea9f4098`。

以上只读取代码、文档和权重元数据；未下载GB级权重、未启动新训练、未改默认模型。
