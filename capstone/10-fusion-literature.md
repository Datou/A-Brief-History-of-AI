# 10 — 融合：按 BEVFusion / BEVDepth 的路线重做

你的纠正对：**FSD 是纯视觉，不涉及多模态融合**，拿它当融合范例是我搞错了。这一份换成真正做融合的文献。

---

## 一、两个真正做融合的方案（一手来源）

### BEVFusion（MIT，ICRA 2023）——[项目页](https://hanlab.mit.edu/projects/bevfusion) / [arXiv:2205.13542](https://arxiv.org/abs/2205.13542)

**它点名批评的正是我之前那种做法。** 摘要原文：

> Recent approaches are based on **point-level fusion**: augmenting the LiDAR point cloud with camera features. However, the **camera-to-LiDAR projection throws away the semantic density of camera features**, hindering the effectiveness of such methods, especially for semantic-oriented tasks (such as 3D scene segmentation).

它的做法：**把多模态特征统一到共享的 BEV 表示空间**（"nicely preserves both geometric and semantic information"），并为此优化了 BEV pooling，**延迟降低 40 倍以上**。结果：nuScenes 上 3D 检测 mAP/NDS **+1.3%**、BEV 地图分割 mIoU **+13.6%**，计算量还低 1.9 倍。

**可迁移的结论**：融合要发生在 **BEV 空间**，不要在点级（把相机特征投到 LiDAR 点上）或决策级做。我前面几版的"决策级 OR"和"按域采纳"正好是最差的那一类。

### BEVDepth（AAAI 2023）——[arXiv:2206.10092](https://arxiv.org/abs/2206.10092)

核心观察（摘要原文）：

> depth estimation in recent approaches is **surprisingly inadequate** given the fact that **depth is essential to camera 3D detection**

解法：**显式深度监督**（用 LiDAR 点云给相机分支提供深度标签）+ 相机感知的深度估计模块 + **Depth Refinement Module** 抵消不精确反投影的副作用 + Efficient Voxel Pooling + 多帧。结果：nuScenes test **60.9% NDS**，"相机模型的 NDS 首次达到 60%"。

**可迁移的结论**：相机分支要能做 BEV，前提是**它有可靠的深度**。没有深度就只能像 IPM 那样假设"所有像素都在地面上"——立着的东西全糊。

---

## 二、我之前的实现踩的正是这两个坑

| 文献指出的坑 | 我之前的做法 | 本轮的修正 |
|---|---|---|
| 相机分支深度不可靠（BEVDepth） | IPM：假设所有像素在地面平面 | **LSS lift-splat + 逐像素深度**，深度来自 LiDAR 投影监督 |
| 点级 / 非 BEV 空间融合（BEVFusion） | 决策级 OR（v1）、按域采纳（v2） | **在共享 BEV 空间合并** |

---

## 三、本轮实现的管线（`bev-poc/fusion-lss.mjs`，可运行）

```
1. 相机图（逐像素光线投射）        640x360，178 ms，记录每像素【类别 + 深度】
2. LiDAR -> 图像稀疏深度            31569 点中 7872 个投影进画面  ← 这一步就是 BEVDepth 的显式深度监督
3. 近邻填充得到逐像素深度            122075/230400 = 53.0% 的像素拿到深度
4. LSS lift-splat                  用每像素自己的深度恢复 3D 位置，再落到 BEV 网格
5. LiDAR 分支                      点云高度 > 0.3m
6. BEV 空间融合                    两条 BEV 在共享空间合并
```

**一个必须写进课程结论的数字**：LiDAR 只能给 **53% 的像素**提供深度，**剩下 47% 无法 lift**。这正是 BEVDepth 要用"学习出来的深度 + 深度精修模块"的原因——纯几何监督覆盖不到全图。

---

## 四、实测数字，以及为什么它们不能直接用来证明"融合更好"

| 方法（全局，真值 = 车辆∪行人∪建筑∪树，11450 格） | 精确率 | 召回率 | F1 |
|---|---:|---:|---:|
| IPM（无深度） | 0.223 | 0.077 | 0.114 |
| LSS + LiDAR 监督深度 | 0.065 | 0.001 | 0.003 |
| LSS + 真值深度（上界，非可用） | 0.038 | 0.001 | 0.002 |
| LiDAR 几何 | **0.310** | 0.009 | 0.017 |
| BEV 空间融合 | 0.224 | 0.009 | 0.018 |

看起来 LSS 很差，但我查清了原因，**不是算法错**：

- 诊断显示相机图里 **180,161 个障碍像素中有 163,858 个正确落进了 BEV 网格**（建筑 131k px、车 49k px），所以 lift-splat 的反投影是对的。
- 问题在**真值定义**：相机只能看到建筑的**正面**，而我的真值是建筑的**轮廓体积**。相机分支标记了 **287 格**表面，而建筑占 **11450 格**体积——**壳 vs 实心块**，召回率必然趋近 0。
- 同样的道理压在 LiDAR 分支上：它的精确率 0.310（标记都落在真物体上）但召回率 0.009（只给表面）。

**所以：几何管线不能拿"体积真值"来评。** 论文里那些 +1.3% mAP / +13.6% mIoU 的收益，是**带学习头**的模型拿到的——学习头会把"看到的表面"补成"完整的物体占据"，这正是 BEV/occupancy 网络在学的东西。

**我们目前能真实验证的**（不依赖训练）：
1. 管线结构正确（深度监督 → lift-splat → BEV 空间融合）
2. 深度监督覆盖率 **53%**（其余 47% 必须靠学习深度）
3. 双目/多传感器**可观测域互补 +51%**（`08` 号文档，纯几何，与感知无关）

---

## 五、本轮我在自己的代码里抓到的两个问题（都要记下来）

1. **一个数据泄漏**：为了省事，我在 LiDAR 可见性判据里加了一句 `gtOcc[i] && ...`——用真值判断"看不看得见"。**这是泄漏**，已删除。这个项目从第一天就在防"模型读到真值"，结果我自己在评估脚本里犯了同一个错。（防法：评估脚本也要过 `no-leak` 检查。）
2. **一个已知的保守偏差**：删掉泄漏后，LiDAR 可见性判据会把"物体自身所在的格子"判成不可见（因为射线被它自己挡住）。正确做法需要 `owner`/tag 映射（`render.mjs` 里已经实现过），本轮没来得及搬过来。**所以第四节里"按域评"的那张表目前不可信，只有全局表可用。**

---

## 六、下一步（按优先级）

| 优先 | 任务 | 为什么 |
|---|---|---|
| 1 | 把 `owner`/tag 映射搬进 `fusion-lss.mjs`，修好按域评估 | 现在按域表不可信 |
| 2 | 定义**表面真值**（模拟器能算：每个物体哪些表面朝向哪个传感器） | 让几何管线有公允的分数，也让学生知道"几何能拿到的上限" |
| 3 | 训一个 BEV 头（`07` 号文档的 B2/B4 级），用论文的指标（mAP/mIoU）评 | 论文那些收益只有带学习头才拿得到 |
| 4 | 时序对齐（`09` 号文档里 Tesla 的第 4 步） | 我们完全没做时序 |
| 5 | 把评估脚本纳入 `npm run no-leak` | 上面第 1 条泄漏说明评估侧也需要防 |