# 互动作业 GUI 样式归返文档

本文档用于统一当前和未来所有互动作业的视觉与交互外壳。互动作业统一放在 `interactive-assignments/` 目录内。当前统一入口为 `interactive-theme.css`，互动作业 HTML 需要在自身页面样式之后引入它，并在 `body` 上声明 `canvas-assignment` 与作业类型类名。

## 设计目标

1. 所有互动作业都采用“画布为主、悬浮 UI 为辅”的界面结构。
2. 学生的注意力优先落在可操作画布、模型状态、训练过程或可视化网络上。
3. 控制、统计、说明、图例都以悬浮面板承载，不再使用普通文章页式布局。
4. 配色、圆角、阴影、间距、按钮状态和图例样式保持统一，避免每个作业单独发展一套视觉语言。
5. 新增作业只需要复用同一主题入口和少量作业类型类名，就能进入统一外观体系。

## 页面结构

每个互动作业页应遵循以下结构：

```html
<link rel="stylesheet" href="interactive-theme.css">
<body class="canvas-assignment xxx-assignment">
  <header class="top">...</header>
  <main>
    <section class="workflow">...</section>
    <section class="grid">
      <aside class="panel">控制</aside>
      <section class="stage 或 board-wrap 或 workbench">主画布</section>
      <aside class="panel side">状态与解释</aside>
    </section>
  </main>
</body>
```

MENACE 这类大型空间作业可以继续使用 `canvas-mode`、`canvas-page`、`canvas-world`、`hud`，但也必须额外声明 `canvas-assignment`。

## 视觉 Token

统一 token 定义在 `interactive-theme.css` 的 `:root` 中：

| Token | 用途 |
|---|---|
| `--ia-ink` | 正文、标题、主要图形描边 |
| `--ia-muted` | 辅助说明、次级标签 |
| `--ia-line` | 面板边框、图表边线 |
| `--ia-paper` | 普通课程页纸面背景 |
| `--ia-panel` | 悬浮面板半透明白底 |
| `--ia-soft` | 统计卡、提示块浅底 |
| `--ia-green` | 主操作、当前状态、正确/积极反馈 |
| `--ia-blue` | 次主操作、模型输出、蓝色类别 |
| `--ia-amber` | 训练过程、警示但非错误信息 |
| `--ia-red` | 危险操作、错误、负反馈 |
| `--ia-violet` | 特殊状态或补充类别 |
| `--ia-canvas` | 全屏画布底色 |
| `--ia-shadow` | 普通悬浮层阴影 |
| `--ia-float-shadow` | 重点悬浮层阴影 |

新增颜色必须先判断是否能映射到这些 token。确需新增时，应加入 `interactive-theme.css`，不要只在单页内硬编码。

## 布局规则

1. 桌面端默认全屏画布，不让页面纵向滚动。
2. 标题固定在左上角，标题卡只显示返回入口和作业名；长说明不在桌面首屏显示。
3. 主控制面板悬浮在左侧，状态/解释面板悬浮在右侧。
4. 图例贴近主画布下方或画布内部，不放进正文流。
5. 流程说明使用 `.workflow`，桌面端悬浮在底部；窄屏端回到正常文档流。
6. 移动端和窄屏端允许恢复单列滚动布局，优先保证可读和可操作，不强行悬浮。

## 组件规则

### 悬浮面板

使用 `.panel` 作为基础容器，标题区用 `.panel-head`，内容区用 `.panel-body`。面板圆角保持 8px，阴影使用主题文件定义，不在单页额外加大。

### 按钮

主操作使用 `.btn` 或 `.primary`，危险操作使用 `.danger` 或红色 token，次级操作使用 `.secondary`。同一组按钮应保持一致高度，桌面端建议 36-42px。

### 画布

每个作业必须有一个主画布区：

| 作业类型 | 主画布类 |
|---|---|
| MENACE | `.canvas-page` / `.canvas-world` |
| DQN | `.board-wrap` + `#boardCanvas` |
| 梯度下降 | `.canvas-wrap` + `#plotCanvas`，网络结构用 `.network-canvas` |
| CNN | `.workbench` 内的 `#drawCanvas`、训练图表和网络可视化 |

画布允许用 HTML/SVG/Canvas 混合实现，但主交互区域必须呈现为可拖拽、可点击、可观察的画布空间；控制不应挤占主画布。

### 状态与反馈

即时状态使用 `.toast`、`.status` 或右侧 `.side` 面板。训练指标使用 `.stats .stat`。数值变化应尽量靠近作业核心，不放在页面底部说明文字里。

## 新增作业接入清单

1. 在 HTML 内部样式之后引入：

```html
<link rel="stylesheet" href="interactive-theme.css">
```

2. 给 `body` 增加：

```html
<body class="canvas-assignment new-topic-assignment">
```

3. 使用 `.top`、`.workflow`、`.panel`、`.panel-head`、`.panel-body`、`.stats`、`.legend`、`.btn` 等统一类名。
4. 主画布用独立容器包住，并给容器一个稳定类名，例如 `.stage`、`.board-wrap`、`.simulation-canvas`。
5. 如需特定布局，只在 `interactive-theme.css` 中新增 `.new-topic-assignment ...` 覆盖，不把全屏悬浮规则散落到单页。
6. 桌面端检查 1366x768 和 1440x900；移动端检查 390x844。重点确认按钮不重叠、主画布不空白、状态面板可读。

## 当前页面状态

| 页面 | 状态 |
|---|---|
| `interactive-assignments/menace-interactive.html` | 已接入统一主题，保留全屏火柴盒画布与 HUD |
| `interactive-assignments/dqn-interactive.html` | 已接入统一主题，小车平衡物理场景与 Q-network 可视化成为中心画布，控制与 Q 值解释悬浮 |
| `interactive-assignments/gradient-interactive.html` | 已接入统一主题，分类画布与网络结构成为中心区域，训练控制和解释悬浮 |
| `interactive-assignments/cnn-interactive.html` | 已接入统一主题，手写画布固定为左侧悬浮输入，标注/训练/推理面板悬浮在右侧 |
| `interactive-assignments/llm-interactive.html` | 已接入统一主题，Tiny LLM 网络结构、训练 checkpoint 输出和能力评分成为中心观察对象 |

后续若新增语音识别、MCTS、Embedding、LLM、Diffusion 或 Agent 作业，应先从本文件的结构开始，不再复制普通课程正文页布局。
