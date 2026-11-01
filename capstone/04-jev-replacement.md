# 04 — 能不能用 Qwen-2.5-1B-RLCD 替代 Jev？

> **定位更新**：Jev 不是必须的——本项目主线是端到端（CNN -> trajectory）。这份文档的定位因此改为：
> **7B 本地模型是「端到端之外的第二条决策路线」（`07-bev-curriculum.md` 路线 D）**，与 BEV 路线共用同一个输出接口，不替代任何东西。

## 结论

1. **能替代的是「依赖形态」，不是「能力等级」。** 把远端付费 API 换成**本地、离线、零成本、可 pin 版本**的推理——这正好解决 `01-review.md` R6 的全部四个问题（不可复现 / 不可离线 / 额度限流 / 延迟不可控）。
2. **但 `Qwen-2.5-1B-RLCD` 本身不是模型，是一套并行约束解码器。** HF 上那个仓库 **零权重**（`usedStorage: 0`，无 `safetensors`、无 adapter，112 KB 纯代码），运行时加载的是原生 `mlx-community/Qwen2.5-1.5B-Instruct-4bit`；仓库里没有任何训练代码、没有 RL，"RLCD" 只是代码里的别名。
   所以正确的说法是：**用「并行约束解码 + 一个真实的小模型」替代 Jev**，而不是「用这个模型替代 Jev」。
3. **1B/1.5B 不能当 Planning Track 的正式 baseline。** 实测主字段准确率 58%，而多数类基线是 54%——等于没学到东西。要 7B（96%）。

## 实测证据

数据来自独立复现研究 [`rorshopping/jev-on-a-laptop`](https://github.com/rorshopping/jev-on-a-laptop)（MIT），引擎指向 [`harshatheg/Qwen-2.5-1B-RLCD`](https://huggingface.co/harshatheg/Qwen-2.5-1B-RLCD)（Apache-2.0 声明，但无权重）。

| 事实 | 数据 |
|---|---|
| 28 字段并行决策延迟（1.5B 4bit，M5 Air 16 GB） | **0.41 s**（同一模型 naive 逐 token 写 JSON 要 3.3 s，7.9x） |
| 结构合法性 | 并行约束路径 **100%** schema 合法；三个模型（1.5B/7B/8B）naive 路径**全部**不可靠 |
| 主字段准确率（24 case x 3 字段） | 1.5B **58%**（多数类基线 54%）/ 7B **96%** / 8B 92% |
| 全字段同时正确 | 1.5B 50% / 7B 72% / 8B 85% |
| TypeSafe 公开评测 343 对（like-for-like） | Jev 官方 **86.6%** vs 本地 Qwen2.5-7B **73.8%** —— **落后约 13 点** |
| 置信度是否可靠 | ❌ 7B 在 20 个错误字段中有 **13 个**置信度 > 0.90 |
| GPU 后端（非 Apple）延迟 | 8 字段 51.8-60.1 ms；27 字段 83.8-240.9 ms（CUDA Graphs 可提速） |

**局限要说清**：24 case 那组是规则构造标签 + 合成样本，n 很小，不能与 TypeSafe 的评测直接比。真正可信的是 343 对那一组：**本地小模型落后 Jev 约 13 点**。

## 为什么「并行约束解码」正好适合驾驶决策

JevPilot 的请求形态本身就是 **typed fields**，不是自由文本（`src/jev-request.js`）：

| 字段 | 类型 | 选项数 |
|---|---|---|
| `motion` | enum | 2（drive / stop） |
| `vector` | enum | 12（`CANDIDATE_COUNT`） |
| `route` | enum | 路网候选数（仅在偏离 30 m 超过 6 s 时才问） |

一次前向、按字段取 logits、softmax 选值 —— 直接得到三件事：

1. **结构上不可能输出非法 JSON**（键/枚举由 schema 保证）；
2. **每个字段天然带概率分布**，正好填 JevPilot 已经在用的 `probabilities` 字段；
3. 延迟落在 JevPilot 现有 250 ms / 650 ms 节奏之内（`decisionInterval()`）。

也就是说：**计划书 Phase 6 想要的 `Left 17% / Straight 68% / Right 11% / Brake 4%`，用这条路是"真概率"，而不是编出来的数字。**

## 建议的落地形态（三档，按课程梯度）

| 档 | 用途 | 模型 | 延迟 | 备注 |
|---|---|---|---|---|
| **A（正式）** | Planning Track 的本地 baseline | Qwen2.5-7B-Instruct（4bit） | GPU 约 100-600 ms | 4090 24 GB 上约 5 GB 显存；离线、零成本、可 pin revision |
| B（教学） | UI 演示、课堂即时反馈 | Qwen2.5-1.5B | 约 400 ms | 只做演示；58% ≈ 基线，**不能当对手** |
| C（参考上限） | Jev trace 冻结，不参与排名 | — | — | 保留 Jev 的"答案"作参照，零网络调用 |

**本机环境已确认**：Node 25.4 / Python 3.13 / **RTX 4090 24 GB**。7B-4bit 完全放得下，且 GPU 后端已有现成实现可参考。

## 与「固定算力」的关系（这是额外收益）

本地推理把课程正文承诺的「**在固定算力下**」从口号变成可执行规则：

- 训练侧：单卡 <= 30 分钟 + 参数量 <= 20 M（或声明所用模型 revision）
- 推理侧：**每决策 tick 墙钟 <= 预算 ms + 显存 <= 上限 + 模型 revision 固定**

Jev 时代做不到这件事（远端、按 token 计费、网络抖动、`jev-latest` 会漂移）。**换成本地模型之后，「公平」第一次真的可执行。**

## 四条红线

1. **不要把 confidence 当可靠度**：7B 在 20 个错误字段里 13 个置信度 > 0.90。UI 显示概率时必须注明「softmax 代理值，非校准概率」。
2. **不要用 1B/1.5B 当 Planning Track 正式基线**（58% ≈ 多数类基线）。
3. **不要把「本地模型 ≈ Jev」写进课程材料**——公开评测上差约 13 点。
4. **不要依赖那个 0 权重的 HF artifact 当"模型"**。要的是它的**解码结构**：自己写约 200 行（logits 掩码 + 单次前向 + 按字段 argmax），或者用 MIT 许可的那份实现。Qwen2.5 权重本身是 Apache-2.0，可以放心用。

> 名字提醒：社区那个 "RLCD" 与 Meta 的论文 *RLCD: Reinforcement Learning from Contrastive Distillation* **不是一回事**（前者自称 Reinforcement Learning for **Calibrated Decisions**，且代码里没有训练）。写课程材料时别把两者混起来。

## Phase 6 之前要做的 PoC（P6-0）

把 JevPilot 的 `state` 表喂给本地 7B，用并行约束解码产出 `motion` / `vector`，与 Jev trace 在同一批场景上比一致率。

**验收判据**：

| 项 | 目标 |
|---|---|
| 与 Jev 的选择一致率（20 个场景） | >= 60% |
| 单次决策延迟（4090，4bit，预热后） | <= 650 ms |
| 显存占用 | <= 8 GB |
| 零网络调用 | 断言：进程内无 socket 建立 |
| 输出合法性 | 100%（schema 保证，反例测试：选项数变化的场景） |

**若一致率过低**：退回「本地规则 Planning baseline」（`RuleAgent`，直接复用 `decisionOptions()` / `projectVector()` 打分选优），Jev 仅作参考上限。**这条退路是零风险的，务必先做出来再谈 7B。**