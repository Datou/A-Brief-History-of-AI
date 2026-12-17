# 统一重建：道路与全体交通参与者

当前候选为[RGB主导共享表面生成器](../../../out/check/anna-rgb-geometry-20261211/PLAN.md)：`rgb_data.py/rgb_model.py/rgb_objective.py/train_rgb_anna.py`增加完整图像特征、连续道路与主体表面、全幅RGB监督和可信射线约束。旧点云主导任务已停在4,256步，新任务两组同随机初值已完成各50,000步，主验收仍是默认尾追，终点未判通过。下文保留旧结构历史。

2026-12-11旧阶段的[ANNA新网络从头训练](../../../out/check/anna-scratch-chase-20261211/PLAN.md)：`anna_model.py`为三层编码器/共享高斯解码器，含全交通主体补全；已在4,256步停止。以下保留旧自研基线的结构与数据处理说明。

共享权重从多个片段的车载RGB、LiDAR与估计轨迹直接学习，输出可组合的高斯。网络格式为 `unified-road-actors-v5`，道路、四轮车、摩托和行人共同训练；建筑保留固定源观测表示。尚未替换学生的正式教师目标，不能由单张示例宣称全体主体达标。

## 当前模型

`model.py` 的同一个点特征编码器处理RGB采样、局部坐标、点间距、观测有效性和类别，融合组件内部邻域与整体形状特征。道路和交通主体分别使用共享预测头；主体头以类别条件区分四轮车、摩托和行人，跨所有片段复用，不设置车型名、片段ID或实例ID的可训练查找表。`vehicle` 模块名仅为兼容早期共享权重，实际覆盖三类主体。

道路基于源LiDAR地面高度图，源RGB在最近地面首回波附近投到这个表面，以保留标线纹理。这些纹理样本不是新增的实测LiDAR回波。地面厚度固定5mm，竖直修正不超过2cm；横向修正、足迹与颜色由网络预测。当前约束主要适用于现有近似平路素材，坡面法线尚未单独建模。

车辆观测统一到车体局部坐标；主体尺寸特征来自源点云范围，实际框只用于归属与位姿。源点高斯保留可学习残差，另有128个跨车辆共享、由观测特征条件化的查询点，用于学习稀疏区域的形状补全。查询点明确标记为 `prior`，不作为真实LiDAR支撑；未观测的补全不能自动获得高置信度。

统一渲染道路、三类主体和固定上下文，共用深度/透明度排序处理遮挡。训练先均衡类别，再在类别内均衡片段和可见相机，避免小行人被大量车辆/路面像素吞掉。四类损失分别归一化，包含真实图像边缘、主体覆盖、LiDAR深度和回波前空域项；额外检查亮色无彩地面像素作为标线代理，不能将其冒充精确车道线语义。空域项只惩罚实测首回波前方，不将背后未知空间当空域。

天空由源相机上部平坦色块的众数颜色合成在朝上且未被高斯遮挡的射线后方，补上早期实现的黑底。该方法只适用于当前近似纯色天空，不是一般天空分割/天气模型，也不计作几何或主体覆盖。车辆重叠框里的点按实际平面距离分配唯一主体归属，避免大框因尺寸归一化抢走邻近行人；框高容差与旧教师一致为0.3m，不能把重叠区/车顶点丢进背景。重复轨迹仍可能把同一物体分成多个组件，后续验收需关注。离场主体虽然不进入目标场景，但仍遮挡源图像的路面纹理投影。

全覆盖初查发现静止车辆被旧运动筛选排除。`reconstruction_tracks(..., include_stationary=True)` 保留运动主体，另接纳反复被自动检测、尺寸合理的静止主体：四轮车至少6次观测，其余两类至少3次；单次杂点和明显杆状轨迹不升级。此门槛来自传感器标签，不证明完全没有假阳性，仍需逐主体复核。

`surfaces.py` 的可选初始化从源点邻域协方差估计薄表面高斯。只对四轮车/摩托的稳定平面邻域启用，行人和不稳定邻域保留体积表示，避免把肢体或稀疏结构强行压扁。它改变源表示，不引入目标图像或外部预训练权重；其开关随检查点保存。第一遍同权重对照不能替代重新联合训练后的验收。

同帧自渲染诊断发现，物理邻点间距决定的高斯半径在学习前就会抹糊细节。`prepare_texture.py` 对各类主体统一补充源RGB纹理：首回波附近2.25像素内、局部表面和深度一致才投影，不穿透前景取色；新纹理不是额外实测LiDAR。`resolution.py` 的可选 `--pixel-footprints` 约束来自源相机距离/焦距，不依赖目标图像或目标视角。它目前是径向距离近似，未做每个源节点的逐相机可见性筛选。源纹理/像素足迹开关随权重保存，推理沿用相同策略。37窗口固定权重对照改善了细节指标，但行人覆盖仍不足，尚不能算普遍达标。

进一步逐组件追踪发现，固定背景的过大高斯会盖住主体，而主体头不能修改背景。`--context-pixels 2` 配合 `--pixel-footprints` 对所有固定背景统一限制源像素足迹，保留原位置/颜色与实测几何，不修改道路，也不按车型筛选；限制随检查点保存。它不是建筑表面模型，可能暴露背景稀疏孔洞。完整442窗口复查中32/35车型中位数改善，但仍有SUV等退化，赛车重影、长车遮错主体未解决，不作全面通过或默认权重提升。

v7曾完成250步验证，原750步计划因失败回看而停止。独立候选 `unified-road-actors-v7-context2` 使用同一份250步学习权重，仅改变源表示，新增优化步数0；输入模式已由 `infer.py`/批处理继承。当前整体改善主要来自源表示修正，新增续训没有证明额外收益。完整证据与失败清单：[本轮报告](../../../out/check/unified-20261205/REPORT.md)。

这是共享的条件式点云重建器，RGB目前通过深度检测后的点特征与路面纹理进入，没有完整的二维图像特征网络或G3R式学习优化器。应以留出收益与细节检查决定升级，不能因网络共享就宣称已经学会通用车辆结构。

## 统一轨迹归属与跨帧对齐

完整442窗口与额外三段素材的冻结权重结果、剩余退化和连续帧视频见[归属与对齐报告](../../../out/check/motion-20261205/REPORT.md)。后续[ANNA共享训练对照](ANNA.md)单独记录方法迁移、三臂实验和人工审查位置。

`prepare_texture.py --motion-consistency` 启用同一套传感器归属与配准规则，适用于所有日志，不读取车型名称、采集身份或网格。`motion.py` 只估计坐标关系，不训练逐车网络或高斯属性；高斯解码器仍是一份跨片段共享权重。

- 断轨拼接同时检查尺寸、方向、速度、外推位置与双方候选唯一性，替代仅凭端点接近的拼接。
- 同体碎片须有多帧框重合、接触的实测几何、相容的高度/方向/整体尺寸。三方歧义不强行合并；合并保留原成员框的并集，避免丢掉轮胎与车身点。
- 刚体坐标修正使用带颜色匹配的点到面配准。对大初始误差，只沿有表面法线支持的方向提出初始化；异常情况下通过互相校验的源帧位姿图传递配准，不只对齐到一帧。
- 留出一个源帧时重建不包含它的位姿图，验证几何、长尾误差与RGB。已被验证为异常的源位姿也要修复，再插值目标时刻；不能将错误源位姿重新混回去。收益须高于源点分辨率，RGB退化超过一个量化级不接受。非刚性行人不做刚体肢体配准。
- 碎片身份相容但运动融合不可信时，恢复原来的独立归属；实测点不会因“清理重影”被直接裁掉。

源/目标帧、监督范围和片段划分保持固定；目标RGB/LiDAR不进入这条修正链路。自动标签/位姿仍是整段日志的离线估计，沿用前述定位评测边界。快照保存源变换、存活标记与轨迹别名；缓存和检查点绑定运动代码及构造器哈希，旧策略不会被静默复用。

可用 `check_motion.py` 验证归属守恒、相邻/相向车辆不误并、平面不可观测方向、异常源帧修复、位姿图组合和缓存失效；加入 `--clip ... --frame ...` 可在真实片段上注入配准失败，检查回滚是否得到与未合并完全相同的输入。`check_unified.py --motion-consistency --clip ...` 另验证替换目标帧后源输入和源位姿不变。严重遮挡、方向/运动歧义或缺乏可重叠源表面时仍会保守回退，不能保证补出未观测结构。

## 数据与隔离

普通窗口用中心帧前后各4、8帧作为输入；`--track-windows` 根据传感器轨迹补充窗口，使用前后各1、2帧，摩托和行人取多个实际观测时刻，降低长时融合的动作模糊。中心帧六路图像与LiDAR只用于目标监督。它是离线重建，允许未来源帧，不是在线因果预测。自动标注/位姿为整个传感器日志的离线估计，因此不是独立于目标传感器的定位测试；目标RGB不会进入输入取色，目标LiDAR不会进入初始化点云或尺寸特征。

`data.py` 只读传感器日志和v7自动标签，不读仿真身份/位姿、网格、轨道真值或旧教师图。主体的点按估计轨迹归属，其他时刻出现但目标时刻不在场的主体不会残留为静态拖影。`prepare_articulated.py --include-stationary` 创建独立源表示对照。最近单源行人在13个含行人验证窗口的同权重对照中由16.22降到15.60dB，覆盖由0.608降到0.535，未采用。`source_profiles.py` 为后续联合训练保留原多帧行人组件，同时保留新静止车辆归属；源文件、帧、标签指纹必须完全匹配，不做跨片段身份配对。多帧的肢体动作对齐仍是已知问题。

26段训练前缀素材中，`tr-10206-town`、`tr-10207-city` 全片段留作验证，其余24段用于训练。另在独立目录硬链接三段历史传感器日志并重新生成标签：`te-9506-town` 作有行人的验证，`te-9511-city`、`te-9512-town` 作额外测试，原标签和教师不改。2段新 `te-` 红灯/环岛也只作测试。验证/测试片段不更新网络，验证用于选权重；此划分不代表未见车型泛化。历史335段没有批量加入训练。

缓存绑定版本、标签/index SHA256与传感器文件大小/修改时间签名。改变输入须准备新缓存，旧缓存会拒绝使用；本地文件假设不可原地修改并伪造相同时间与大小。新增窗口可无损压缩，已有普通窗口可原路径复用。按片段分片的工作进程写各自清单，合并后再训练，不能边变清单边恢复训练。训练恢复要求同一清单与划分，并恢复优化器和随机数状态；阶段升级可显式 `--init-from` 复用兼容网络，而不是重新随机初始化。共享权重保留 `best.pt` 与 `latest.pt`，不按片段重复保存网络。

`prepare_cache.py` 可额外生成精确的CPU输入/PCA缓存：完整源缓存字节与表面变换代码参与键值，原文件或算法改变时不复用。默认只生成表面模式，原压缩窗口和清单不改。评测仅缓存只读输入，不缓存网络输出；传感器签名在首次读取每段时检查，评测结束再次核对，标签/index每次仍核对。空间不足会停止缓存，不删除原始素材。

压缩窗口先完整解压到内存，再由Torch读取，避免zip读取器在gzip上反复回退、重复解压；单次读取增加一份窗口大小的临时内存，不改变原文件或张量。源表示消融须用 `source_profiles.freeze_targets()` 固定原来的目标监督掩码：目标RGB/depth/相机与输入指纹必须一致，否则拒绝。改变源地面拟合或主体接纳可能间接改变原先重算的目标类别，因此源表示对照不能同时重算计分范围。

## 运行

在已配置CUDA/gsplat的环境运行。Windows若需要编译扩展，先载入Visual Studio的 `vcvars64.bat` 环境。数据缓存、权重与场景状态放E盘，不写入Git。

```powershell
py -3.12 capstone/reality-view/unified/data.py --root E:/reality-data/coverage-v2 --extra-root E:/reality-data/unified-eval-source --out out/check/unified-20261205/actor-cache --reuse-cache E:/reality-data/unified-cache-v4 --track-windows --compress --episodes 3
py -3.12 capstone/reality-view/unified/check_unified.py
py -3.12 capstone/reality-view/unified/train.py --manifest C:/Users/doggi/.codex/data/reality-unified-complete-actors-v1/manifest.json --out E:/reality-data/runs/unified-road-actors-v6 --validation tr-10206-town tr-10207-city te-9506-town --init-from E:/reality-data/runs/unified-road-actors-v5/best.pt --surfaces --lr .00015 --steps 1500 --eval-every 500
# 恢复时加入 --resume；--steps 是总步数，不是追加步数。
py -3.12 capstone/reality-view/unified/eval.py --run E:/reality-data/runs/unified-road-actors-v6 --out out/check/unified-20261205/complete-actors-validation
py -3.12 capstone/reality-view/unified/audit_actors.py --run E:/reality-data/runs/unified-road-actors-v6 --out out/check/unified-20261205/fleet-v6
py -3.12 capstone/reality-view/unified/infer.py E:/reality-data/coverage-v2/tr-10207-city --checkpoint E:/reality-data/runs/unified-road-actors-v6/best.pt --out E:/reality-data/runs/unified-road-actors-v6/predictions/tr-10207-city --frames 50
```

以上保留v6基线的复现命令。本轮源表示候选已保存并绑定模式，可直接复查，不启动续训：

```powershell
py -3.12 capstone/reality-view/unified/eval.py --run E:/reality-data/runs/unified-road-actors-v7-context2 --split test --out out/check/unified-current-test
py -3.12 capstone/reality-view/unified/infer.py E:/reality-data/coverage-v2/te-queue-11300-city --checkpoint E:/reality-data/runs/unified-road-actors-v7-context2/best.pt --out E:/reality-data/runs/unified-road-actors-v7-context2/predictions/te-queue-11300-city --frames 214 --source-step 1
```

`infer.py` 加载同一共享权重直接预测，场景优化步数为0；场景状态保存组件、局部/世界坐标、来源帧、权重和输入指纹，重复调用复用有效结果。检查点同时指定表面初始化、单源行人、静止主体策略；`--source-step` 改变源帧间隔时旧快照会拒绝复用。场景文件是窗口快照格式，尚不能由旧 `teacher/render.py` 或学生直接加载，也未自动生成高置信轨道目标。单源行人模型默认取前后1、2帧，最初/末尾2帧不能预测；旧批处理仍保守跳过首尾8帧。

`teacher/batch.py` 默认要求 `--shared-checkpoint`，可用 `--shared-name` 选择独立快照目录。它不会静默回退到逐片段优化；旧教师对照必须显式 `--legacy-fit`，其高斯存档也不再删除。不同共享权重的场景缓存不互相覆盖，旧状态会明确报错。

## 验收与人工 Review Guide

当前自动指标只统计真实LiDAR支持附近的图像/边缘误差和渲染主体覆盖，不是完整轮廓或任意轨道画质。传感器支架基线是同样源输入、同样高斯支架直接渲染，不是旧6000步教师。`audit_actors.py` 只在评测侧读取采集身份，逐型号统计次数、片段、低10分位和最差图片；缺乏足够像素范围的主体保留缺口，不算通过。训练片段检查只作诊断，不能混作泛化成绩。还须逐辆检查轮胎、翼片、遮挡重现，场景平均PSNR不能替代这些检查；未通过前不接建筑、不用于替换学生监督。

重点检查五处：

1. `data.py: make_episode()` / `ground_texture()` / `actor_texture()`：源/目标隔离、首回波遮挡、纹理投影支持门限、固定上下文及局部坐标。
2. `model.py: Reconstructor.forward()` / `surfaces.py` / `resolution.py`：跨片段同一权重、地面硬约束、稳定表面法线、源像素足迹约束、四轮车先验点不套到摩托/行人。
3. `model.py: render()` / `reconstruction_loss()`：共同遮挡合成，RGB+ED不重复归一化，车辆不能因像素少而被忽略。
4. `train.py` / `audit_actors.py`：整片段划分、类别与片段均衡、各类验证相机、逐主体最差案例、恢复状态。`source_profiles.py` 保留未退化的行人源表示。
5. `infer.py` / `teacher/batch.py`：0步场景优化、状态复用和版本拒绝、默认不再逐段拟合。

最大不确定性是稀疏点云与轨迹误差会限制轮胎/薄结构，而固定小查询集合可能只学到粗形状。现有35种车辆资产也不足以证明广泛的未见车型泛化；需要后续车型级留出与更多独立形状观测。
