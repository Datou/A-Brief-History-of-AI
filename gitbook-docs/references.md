# 参考资料

以下资料按正文出现顺序排列，括号内标明对应单元和阅读重点。保留的条目都在正文中直接出现或承担关键背景说明。

- [Perceptrons](https://mitpress.mit.edu/9780262534772/perceptrons/)（总览、第一单元）：明斯基与帕珀特 1969 年合著的感知机理论分析，讨论单层感知机的能力边界。
- [Donald Michie 与 MENACE](https://impact.ed.ac.uk/research/digital-data-ai/back-to-the-future-of-edinburgh-ai-legacy/)（第一单元）：爱丁堡大学对火柴盒井字棋机器及其反馈学习方式的介绍。
- [Learning representations by back-propagating errors](https://www.nature.com/articles/323533a0)（第一单元、第二单元）：鲁梅尔哈特、辛顿和威廉姆斯 1986 年关于多层网络反向传播的经典论文。
- [David Hubel Nobel Lecture](https://www.nobelprize.org/uploads/2018/06/hubel-lecture.pdf)（第二单元）：休伯尔与维泽尔关于猫视觉皮层、感受野和方向选择性的研究背景。
- [ImageNet Classification with Deep Convolutional Neural Networks](https://papers.neurips.cc/paper/4824-imagenet-classification-with-deep-convolutional-neural-networks)（第二单元）：AlexNet 在 2012 年 ImageNet 比赛中的经典论文。
- [2018 ACM A.M. Turing Award](https://awards.acm.org/binaries/content/assets/press-releases/2019/march/turing-award-2018.pdf)（第二单元）：辛顿、本吉奥和勒昆获得 2018 年图灵奖的官方说明。
- [Mastering the game of Go with deep neural networks and tree search](https://www.nature.com/articles/nature16961)（第三单元）：AlphaGo 如何结合策略网络、价值网络与树搜索。
- [Mastering the game of Go without human knowledge](https://www.nature.com/articles/nature24270)（第三单元）：AlphaGo Zero 如何从自我对弈开始训练。
- [AlphaDev discovers faster sorting algorithms](https://deepmind.google/blog/alphadev-discovers-faster-sorting-algorithms/)（第三单元）：把算法发现转化为搜索问题的 AlphaDev 案例。
- [A Neural Probabilistic Language Model](https://www.jmlr.org/papers/v3/bengio03a.html)（第五单元）：早期神经概率语言模型和词向量表示。
- [Efficient Estimation of Word Representations in Vector Space](https://research.google/pubs/efficient-estimation-of-word-representations-in-vector-space/)（第四单元）：Word2Vec 的 Skip-gram 和 CBOW 方法。
- [GloVe: Global Vectors for Word Representation](https://nlp.stanford.edu/pubs/glove.pdf)（第四单元）：基于全局词语共现矩阵学习词向量的方法。
- [Sequence to Sequence Learning with Neural Networks](https://papers.nips.cc/paper/5346-sequence-to-sequence-learning-with-neural-networks)（第五单元）：编码器—解码器和 seq2seq 翻译框架。
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)（第五单元）：Transformer 和自注意力架构。
- [Generative Adversarial Nets](https://papers.nips.cc/paper/5423-generative-adversarial-nets)（第五单元）：生成器与判别器对抗训练的 GAN 方法。
- [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)（第五单元）：从加噪到去噪的扩散模型基础。
- [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752)（第五单元）：Stable Diffusion 所采用的潜空间扩散路线。
- [Adding Conditional Control to Text-to-Image Diffusion Models](https://arxiv.org/abs/2302.05543)（第五单元）：ControlNet 如何把边缘、姿态和深度等结构条件接入扩散模型。
- [WaveNet](https://deepmind.google/discover/blog/wavenet-a-generative-model-for-raw-audio/)（第五单元）：用卷积网络逐步生成原始音频波形。
- [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629)（第六单元）：让语言模型交替生成计划片段、动作和对环境观察结果。`r`n- [Toolformer: Language Models Can Teach Themselves to Use Tools](https://papers.neurips.cc/paper_files/paper/2023/hash/d842425e4bf79ba039352da0f658a906-Abstract-Conference.html)（第六单元）：研究语言模型如何学习调用外部 API。`r`n- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401)（第六单元）：RAG 如何把外部检索接入语言模型生成。
- [SWE-bench](https://www.swebench.com/)（第六单元）：用真实代码仓库和测试评估软件工程 Agent。
- [Effective harnesses for long-running agents](https://www.anthropic.com/research/effective-harnesses-for-long-running-agents)（第六单元）：通过初始化 agent、增量工作和跨上下文产物支持长任务。`r`n- [Harness design for long-running application development](https://www.anthropic.com/research/harness-design-long-running-apps)（第六单元）：规划器、生成器、评估器、上下文重置和浏览器评估组成的长任务 harness。`r`n- [Harness engineering: leveraging Codex in an agent-first world](https://openai.com/index/harness-engineering/)（第六单元）：把代码仓库、日志、指标和完成条件组织成适合 Agent 工作的环境。`r`n- [Run long horizon tasks with Codex](https://developers.openai.com/blog/run-long-horizon-tasks-with-codex?site_locale=en)（第六单元）：结构化上下文、检查点和“什么算完成”的长任务实践。`r`n
- [MuZero](https://deepmind.google/blog/article/muzero-mastering-go-chess-shogi-and-atari-without-rules)（第三单元）：学习内部世界模型并进行规划。
- [Tesla Full Self-Driving (Supervised)](https://www.tesla.com/support/fsd)（第七单元）：特斯拉对 FSD 监督式驾驶能力和使用边界的官方说明。
- [Reality View](https://github.com/Datou/Reality-View)（第七单元）：自动驾驶仿真、传感器重建和自动泊车演示。
- [Lift, Splat, Shoot](https://arxiv.org/abs/2011.10566)（第七单元）：把多摄像头图像提升并投影到 BEV 空间的代表性方法。
- [BEVFormer](https://arxiv.org/abs/2203.17270)（第七单元）：利用时空 Transformer 构建 BEV 表示的代表性工作。
