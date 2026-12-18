# 8帧条件 MeanFlow 31M代理：平均超过高斯粗渲染，但尚未“稳定超过”

2026-12-18　[证据摘要](evidence/summary.json) · [训练配置](run-31m-v1/experiment.json) · [步1800评估](run-31m-v1/eval-step01800.json) · [最佳指标](run-31m-v1/best.json) · [训练日志](run-31m-v1/train_log.jsonl)

**结论先行：代理实验跑通，并得到正向但不够稳定的信号——平均 L1 从 Gaussian coarse 的 0.094997 降到生成器 0.086446（−0.008551，约 −9.0%）；32个验证帧中24帧、4个锚点中3个的全部8帧变好；但最简单锚点 tr-10206-town f17 的8帧全部变差（0.06396→0.06855, +7.2%）。按事前“每个 held-out 锚点/帧都要稳定超过”的标准，本次门禁未通过（strict_gate=false）。且画面仍很模糊，只应视为低分辨率代理的诊断结果，不能当作可交付生成质量。**

## 本轮做了什么

1. **从4帧扩到8帧**：新增/复用 `causal_video.conditions(..., frames=8)`、`endpoint_loss`、`sample`；代理用 `Painter` 宽384，参数量 **30,933,123**（几千万量级），随机初始化，无旧 painter/预训练权重，无外部视频先验/VAE。输出 **8帧一组**，分辨率 **160×96**，原生 **5Hz（每帧0.2s，窗口1.6s）**。
2. **目标视角真值**：先用 `render_clean8_truth.py` 给每锚点渲染 `fsd_chase_fit_v2`（默认 yaw0，最终拟合机位）未来 **anchor+1…+8** 的仿真真值；相机轨迹用因果 CAN/actor 外推，不用未来自车位姿；目标 RGB **不含自车**，无自车资产合成。渲染位姿/内参与查询最大误差<1e-7。
3. **配对条件**：`build_clean8_cache.py` 用**冻结** `reality-causal-endpoint-v2-20261211/latest.pt` (step27187) 的因果 reconstructor 产生 `coarse` RGB/`warp`/有效mask/射线/时间；`geometry_view_condition` 去掉绝对位姿FiLM/相机原点通道。没有未来 RGB 进入条件。
4. **数据**：仅用 replay 兼容的 controlled-pass 训练 clips，7个训练clip×4锚点[15,40,66,88]=**28窗/224帧**；held-out 验证2个clip×2锚点 [17,75]×2 = **4窗/32帧**。本轮**只覆盖默认 yaw0 的这一个最终目标视角**，尚未包含57个清洁旋转视角，也不是36Hz原生数据。
5. **训练**：从随机权重，`causal_video.endpoint_loss`（MeanFlow JVP 正则 + 1-NFE endpoint RGB/边缘/时序/类权重）。`train_clean8_proxy.py`，AdamW，batch=1（31M模型160×96 JVP+梯度单步约1s）。共1800步；中间做了cosine warm restart；试过一次难度加权采样(800→1000)反而降性能，随后恢复均匀采样。验证用 seed0/1/2 三次，均值报告；不同seed的标准差最大约0.00031，说明优势/劣势不是随机噪声导致。
6. **基线严格是 Gaussian条件本身**：同一冻结Gaussian、同一目标相机、同一96×160真值下的 `condition['coarse']`；生成器不是和模糊均值/旧小模型比。

## 步1800 held-out结果（3 seed平均；每锚点8帧）

| 验证锚点 | Gaussian coarse L1 | 31M MeanFlow L1 | Δ(生成−Gaussian) | 生成优于Gaussian的帧 |
|---|---:|---:|---:|---:|
| tr-10206-town f17 | 0.06396 | 0.06855 | **+0.00460（变差）** | 0/8 |
| tr-10206-town f75 | 0.10033 | 0.08616 | −0.01417 | 8/8 |
| tr-10207-city f24 | 0.10555 | 0.09467 | −0.01089 | 8/8 |
| tr-10207-city f75 | 0.11014 | 0.09640 | −0.01375 | 8/8 |
| **合并32帧** | **0.09500** | **0.08645** | **−0.00855（−9.0%）** | **24/32；3/4锚点** |

- 初始化（out-layer零权重，warm_start含噪声）的val L1≈0.2978，所以下降不是初始就低。
- 三个难一点的锚点确实一致改善；但**最简单、Gaussian已经很好的 town f17 被生成器抹糊，所有帧变差**。这不是抽取seed波动：seed std 5e-5，三次均值0.06854–0.06863均高于0.06396。
- 视觉板（每张3列=第1/4/8未来帧；上排真值，中排Gaussian coarse，下排生成器）：
  [town f17（失败）](run-31m-v1/images/tr-10206-town-f17.jpg) · [town f75（改善）](run-31m-v1/images/tr-10206-town-f75.jpg) · [city f24（改善）](run-31m-v1/images/tr-10207-city-f24.jpg) · [city f75（改善）](run-31m-v1/images/tr-10207-city-f75.jpg)
- 生成图在96×160下明显更平滑/糊，仍保留错位车影与墙面结构；L1的改善可能部分来自把Gaussian的离群假像素压回条件均值，而非真正恢复细节。不可把它描述成生成质量已过关。

## 判定与下一步

**“生成器能否稳定超过高斯条件本身？”——目前答案：有正向、可复现的平均信号（−9.0%，24/32帧），但还不能说稳定超过（唯一 easy anchor全数退化）。门禁不通过。**

不要据此直接放大到1B。下一轮优先补三件事：
1. **防止把已经好的Gaussian条件抹坏**：给生成器加入保守/门控或残差约束（如预测可信修正、对低不确定区域保持coarse），用训练集自身可观测的confidence/残差统计调门控，不在验证集调阈值；目标至少4/4锚点、32/32帧、3seed都改善。
2. **补足条件与数据**：加入清洁旋转视角的连续8帧目标真值（现在只 yaw0；旋转区尚无训练/验收配对），并检查这些视角是否有 occlusion/覆盖退化。
3. **提高有效分辨率与细节**：论证用轻量自训tokenizer/更省算力的条件架构，或先在160×96验证后再升分辨率；长自回归(上一块生成输出→下一块)尚未测，不能声称已会流式生成。

本轮限制：不是1B、不是多步/少步推理对比、不是长自回归、不是36Hz、不是旋转视角泛化。只验证了“31M、8帧、默认视角、Causal条件、1-NFE”的代理闭环。

## 复现入口

- [render_clean8_truth.py](../../../capstone/reality-view/evaluation/render_clean8_truth.py)（需在 `_audit/jev` 启 Vite: `node node_modules/vite/bin/vite.js --port 5189 --host 127.0.0.1`）
- [build_clean8_cache.py](../../../capstone/reality-view/evaluation/build_clean8_cache.py)
- [train_clean8_proxy.py](../../../capstone/reality-view/evaluation/train_clean8_proxy.py)
- [visualize_clean8_proxy.py](../../../capstone/reality-view/evaluation/visualize_clean8_proxy.py)
- 最终 best checkpoint：`out/check/reality-video8-proxy-20261218/run-31m-v1/best.pt`（约371MB，本地未入git；SHA256见 [evidence/summary.json](evidence/summary.json)），对应step1800。
