# Capstone：AI Driving Arena

课程「人工智能简史」第七单元（具身与 BEV）的**最后大作业**落地文档。

> 起点：课程首页 `index.html:390` 已经把这个作业公开承诺给学生了（互动作业「在线自动驾驶仿真」），
> 但 `interactive-assignments/driving-interactive.html` **目前不存在**，是死链。
> 所以这件事的性质是**兑现已发布的承诺**，不是从零规划一个研究项目。
> 审计基准：`standardagents/jevpilot` @ `e1beeb13b9a928fb76f167f86af584f4ce9cf180`（单 commit 仓库）

---

## 文档地图

| 文件 | 内容 | 什么时候读 |
|---|---|---|
| `01-review.md` | **落地评审**：真实代码审计（带文件行号证据）、10 条风险、范围裁剪、行动项。**R3 已带更正与解决方案** | 开工前 |
| `02-task-breakdown.md` | **Phase 0-8 任务拆解**：交付物 + 可执行验收判据；M1/M2/M3 门禁；关键路径；裁剪顺序 | 排期与站会 |
| `03-interface-spec.md` | **Agent / Trajectory 接口规范 v1 冻结草案**：ego 坐标与已验证变换公式、observation 白名单、action 校验、Track 公平性矩阵 | Phase 1 冻结；学员人手一份 |
| `04-jev-replacement.md` | **能不能用 Qwen-2.5-1B-RLCD 替代 Jev**：它其实不含权重；实测准确率/延迟；三档落地方案；四条红线 | Phase 6 之前 |
| `05-sensor-policy.md` | **传感器视图政策**：相机能看到什么才算合法；候选轨迹线为何是"重度"；用实验裁决；分层实现细节 | Phase 2 第一条 |
| `06-course-text-decisions.md` | **5 处课程正文冲突的裁决**（按「以新规划为准」）+ 需要替换的那句话 + 算力规则空缺 | 改 `index.html` 之前 |
| `07-bev-curriculum.md` | **怎么让学员真的训练出 BEV 模型**：可观测域实测、三域评分、B0-B6 阶梯、四条决策路线、数据覆盖率报告、差异化清单 | Phase 2-5 全程 |
| `lidar-poc/` | **可运行的 LiDAR 隔离 PoC**：14 项断言全通过，含实测性能表 | 现在就能跑：`node test-lidar.mjs` |
| `bev-poc/` | **可观测域实算**：前视相机能看到 BEV 网格的百分之几 | 现在就能跑：`node visible-domain.mjs` |

---

## 四条最重要的结论

1. **技术路线成立，比计划书预期更乐观。** JevPilot 已有 `rng(seed)` 种子化（`src/math.js:11`）、有「seeded runs remain reproducible」测试（`tests/road-recovery.test.js:77`）、有 12 候选 x 3 秒 rollout 的 `projectVector()`（`src/planning.js:220`）、有独立候选规划 worker。计划书想「继承并泛化」的能力**确实存在**。
2. **计划书对 Jev 的两条引用经代码核实完全准确**：输入是纯结构化表格（`src/jev-request.js`，无图像无点云），决策频率 250 ms / 650 ms（= 4 Hz / 1.5 Hz）。「Jev 不能和 Camera-only 模型同组比赛」成立。
3. **Jev 不是必须的，主线是端到端。** 7B 本地模型的价值定位是「**端到端之外的第二条决策路线**」（与 BEV 路线共用同一输出接口），不是替代品；它替换掉的是**依赖形态**（远端付费 API -> 本地离线零成本），不是能力等级：公开评测上本地 7B 落后 Jev 约 13 点。
4. **LiDAR 与调试几何的隔离已经解决并测量过**（`lidar-poc/`）：独立代理碰撞体 + 分层，城市尺度 32 线 x 1024 只要 8.9 ms（`THREE.Raycaster` 方案是 65.5 ms），且清空整个渲染场景后点云逐点不变。
5. **BEV 训练的关键设计已定**（`07-bev-curriculum.md`）：GT 存矢量标签（网格成为学员的设计选择）、评分只在**可观测域**上算（相机路线实测 71.2%；若按 80x80m 协议则只有 23.4%，那会毁掉整个评分）、planner 只看自己的 BEV 以形成因果瓶颈。

---

## 开工第一天要做的三件事

1. **发授权询问邮件**给上游作者（请求 MIT/Apache-2.0，或至少书面许可「教学使用 + 可再发布」）。**收到回复前不公开发布任何 fork。**
2. **定稿「固定算力」规则**（`06-course-text-decisions.md` 末尾有最小可行版本）。课程正文已向学生承诺「在固定算力下」评测，这是公平性的唯一抓手。
3. **给首页死链加占位页**。这件事不依赖任何待裁决事项，现在就能做。

---

## 与本仓库其余部分的接口

| 位置 | 关系 |
|---|---|
| `index.html:388-391` | 已发布的作业描述，**需要按 `06-course-text-decisions.md` 替换一段话**（我未直接改：仓库无 commit，改错没有回退点） |
| `interactive-assignments/driving-interactive.html` | **待创建**（需遵守 `interactive-assignments/interactive-assignment-style-guide.md`，并做 1366x768 / 390x844 双视口检查） |
| `content.md:105-113` | 第七单元正文；本 capstone 是它的「做中学」部分 |
| `student_unknown_concepts.md:140-156` | 第七单元 13 个待解释概念 -> 映射成平台里的可操作实验（见 `02-task-breakdown.md` 第 11 节） |
| `_audit/jev` | 审计用的上游源码副本（0.33 MB）。无 License，**不要提交进课程仓库、不要对外分发**；建议加进 `.gitignore`（当前仓库还没有 `.gitignore`） |

---

## 审计可复现

```powershell
git clone --depth 1 --filter=blob:none --no-checkout https://github.com/standardagents/jevpilot.git jev
cd jev
git checkout HEAD -- src server tests scripts docs package.json README.md vite.config.js
git rev-parse HEAD   # e1beeb13b9a928fb76f167f86af584f4ce9cf180  <- 审计基准，务必 pin 死
```

```powershell
# LiDAR 隔离 PoC（14 项断言）
cd capstone\lidar-poc; npm install; node test-lidar.mjs

# BEV 可观测域实算（无需依赖）
cd capstone\bev-poc; node visible-domain.mjs
```