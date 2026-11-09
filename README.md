# 人工智能简史课程网站

这是一个面向高中生的人工智能入门课程网站。项目目标是用一条清晰的历史和技术线索，把强化学习、神经网络、CNN、搜索、生成模型、推荐系统、智能体和具身智能串起来，并通过浏览器内互动作业让学生直接观察模型如何学习、预测、犯错和更新。

## 项目目标

1. 用单页课程正文承载完整教学叙事，方便课堂投影、阅读和跳转。
2. 用互动作业把抽象概念变成可操作的模型实验。
3. 统一所有互动作业的 GUI：以画布为主场景，以悬浮 UI 承载控制、状态、图例和解释。
4. 保持项目足够轻量，主要由静态 HTML/CSS/JavaScript 组成，可以直接用本地静态服务器运行。

## 目录结构

```text
D:\brilliant
├─ index.html
├─ styles.css
├─ README.md
└─ interactive-assignments\
   ├─ menace-interactive.html
   ├─ gradient-interactive.html
   ├─ dqn-interactive.html
   ├─ cnn-interactive.html
   ├─ llm-interactive.html
   ├─ generate-llm-corpus.py
   ├─ build-tinystories-pairs.py
   ├─ interactive-theme.css
   ├─ interactive-assignment-style-guide.md
   ├─ cnn-interactive.zip
   └─ menace-canvas-check.png
```

## 关键文件

- `index.html`：课程首页和完整课程内容。
- `styles.css`：课程正文页样式。
- `interactive-assignments/*.html`：所有互动作业页面。
- `interactive-assignments/generate-llm-corpus.py`：Tiny LLM 中英平行故事语料生成脚本，可选调用本地 Ollama 扩增。
- `interactive-assignments/build-tinystories-pairs.py`：从 TinyStories 抽取短故事并用本地 Ollama 翻译为中英平行语料。
- `interactive-assignments/interactive-theme.css`：互动作业统一画布与悬浮 UI 主题。
- `interactive-assignments/interactive-assignment-style-guide.md`：互动作业 GUI 归返文档，新作业必须先参考它。

## 互动作业规范

所有互动作业必须放在 `interactive-assignments/` 下，并遵循以下约定：

1. 页面内部样式之后引入 `interactive-theme.css`。
2. `body` 必须声明 `canvas-assignment`，并增加一个作业类型类名，例如 `dqn-assignment`。
3. 桌面端优先使用全屏画布和悬浮面板；移动端可以退回单列滚动布局。
4. 控制区、状态区、图例、流程说明统一使用 `.panel`、`.workflow`、`.stats`、`.legend`、`.btn` 等基础类。
5. 新增颜色、阴影、圆角、布局规则优先沉淀到 `interactive-theme.css`，不要分散在单个作业页里。

## 运行方式

从 GitHub 获取项目及固定版本的模拟器代码（需要有这两个私有仓库的访问权限）：

```powershell
git clone https://github.com/Datou/brilliant.git
cd brilliant
git submodule update --init _audit/jev
```

模拟器依赖本仓库的 `capstone/drive-harness`，应从主项目获取，不能仅单独克隆模拟器。
运行步骤见 `_audit/jev/README.md` 和 `capstone/bev-poc/README.md`。训练数据、依赖和本地产物不在 Git 中。
`minimind` 是独立的可选课程子项目，可按需运行 `git submodule update --init minimind` 获取上游版本。

### 自动驾驶项目

当前运行所需的 BEV 融合权重 `capstone/bev-poc/model/fusion-v5.pt`、灯色权重
`light_head_kenney.pt`，以及模拟器内的 `public/models/driving-v1`、`public/models/road-sign-v1`
已提交。3D 素材及许可证也在模拟器仓库中。运行这些模型无需重新训练；训练数据和中间产物未上传。

准备 Node.js/npm，以及装有 PyTorch、NumPy、Pillow 的 Python 环境。交互运行应使用 CUDA 版
PyTorch 和支持 CUDA 的 NVIDIA GPU；当前本机验证环境使用 Python 3.12。两个终端都从主项目根目录开始。

终端一，启动相机/LiDAR 融合推理服务（PowerShell）：

```powershell
cd capstone/bev-poc
$env:BEV_CKPT = 'model/fusion-v5.pt'
$env:LIGHT_CKPT = 'model/light_head_kenney.pt'
$env:BEV_PORT = '8765'
$env:BEV_ALLOWED_ORIGINS = 'http://127.0.0.1:5174,http://localhost:5174'
python bev-serve.py
```

终端二，启动模拟器：

```powershell
cd _audit/jev
npm ci
npm run dev -- --host 127.0.0.1 --port 5174 --strictPort
```

打开 `http://127.0.0.1:5174/?world=city&seed=42&assets=kenney`。服务与浏览器应在朋友自己的电脑上运行；
GitHub 链接提供源码和权重，未部署在线模拟器。持续负载下的感知延迟仍有局限，见模拟器的
`docs/local-autonomy.md`。

### 课程网站

在项目根目录启动静态服务器：

```powershell
python -m http.server 4173 --bind 127.0.0.1
```

然后打开：

```text
http://127.0.0.1:4173/index.html
```

## 维护原则

- 课程正文和互动作业分目录维护，首页只链接到作业入口。
- 互动作业优先保证可观察、可操作、可解释，不追求复杂模型规模。
- 所有视觉调整先检查是否符合 `interactive-assignment-style-guide.md`。
- 修改作业后至少检查桌面视口 `1366x768` 和移动视口 `390x844`。
- 提交代码修改前先读 `CONVENTIONS.md`（人工逐行 review 协议：最小 diff、不隐藏决策、附 review guide）。
- 地图数据进感知管线（给 BEV/面板提供什么、红线在哪、和业界怎么对齐）见 `MAP-PRIOR-SPEC.md`；代码里的唯一出口是 `_audit/jev/src/map-prior.js`。
