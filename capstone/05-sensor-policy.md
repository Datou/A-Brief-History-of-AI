# 05 — 传感器视图政策：照片不等于理解，但「画上去的答案」也不等于世界

回应你的两点：

> 「传感器相机会把 GT 拍进去，照片和视频不等于理解，车载系统也能跑到真实画面，但这和 BEV 是两码事。」
> 「LiDAR raycast 会打到调试几何，你来想办法规避。」

LiDAR 那条已经做完（`lidar-poc/`，14 项断言全通过，含实测数字）。这一份处理相机那条。

## 一、你说对的部分（先认下来）

- **图像 ≠ 理解。** 真实车的相机确实就拿到真实世界画面，模型仍然要自己从像素里学出「哪里能走、什么会动、我该往哪去」。这是第七单元的主题本身（`content.md:111`）。
- **「画面里有信息」和「被喂了一个 BEV 张量」确实不是一回事。** 前者是感知问题，后者是把结构化真值直接递过去。所以把「相机拍到东西」一律叫泄漏，是错的判断。
- 而且 `nav.destination_ego` 本来就是规范里允许下发给 agent 的字段，所以相机里有终点标记这件事，**信息增量接近零**。

**结论：我不主张把相机里的一切可疑物都清掉。我主张的是一条能落到代码上的判据。**

## 二、判据：真实相机能不能看到它？

| 分类 | 例子 | 处理 |
|---|---|---|
| 物理世界（真实相机看得到） | 道路、建筑、植被、车辆、行人、天空、雾 | 保留 |
| 平台为人类 UI 加的东西（真实相机看不到） | 终点旗、传感器锥、候选轨迹线、碰撞碎片 | 不进 sensor 视图 |

按这条判据，JevPilot 现状分级如下（行号对 `standardagents/jevpilot` 的 `src/scene.js`，审计基准 `e1beeb13`）：

| 对象 | 真实相机能看到？ | 分级 | 理由 |
|---|---|---|---|
| `destination` 终点旗（`scene.js:786-797`） | ❌ | **轻度** | 本是 HUD 标记；但 `nav.destination_ego` 已合法提供终点，信息增量 ≈ 0，可以留 |
| `sensorCone` 传感器锥（`841-851`） | ❌ | 中度 | 纯可视化伪影 |
| `CrashEffects` 碰撞碎片（`852`） | ❌ | 中度 | 只在撞车后出现，但它不是物理世界的一部分 |
| **`RoadVectors` 候选轨迹线（`853`）** | ❌ | **重度** | 见下 |
| 建筑 / 道路 / 车辆 / 行人 / 植被 | ✅ | 正常 | 保留 |

### 为什么候选轨迹线是「重度」而不是「中度」

它不是「世界里的一条线」，它是**平台自己的规划器算出来的答案**。

- 候选由 `decisionOptions()` 生成（`src/planning.js:384`），打分用的是带 GT 的世界状态——上游 `src/simulation.js:1058-1089` 的 `perception` 是**测距过滤后的真值**（精确位置、速度、信号灯颜色、行人是否在过街）。
- 于是屏幕上那条亮线 = 「平台认为正确的走法」。
- 相机拍到它，CNN 完全可以学成「**跟着画好的线走**」，闭环成绩很好，而没学到任何感知能力。

这正是 shortcut learning（捷径学习）。它和「照片不等于理解」不矛盾：**照片当然不等于理解，但如果照片里印着答案，模型就不需要理解了。**

## 三、用实验裁决，而不是继续争论

这件事不该靠说服，应该靠测量。建议做成一个实验——而且它本身就是最好的教学素材：

| 组 | 训练图像 | 其他条件 |
|---|---|---|
| A | 干净图像（DEBUG 层关闭） | 架构、超参、迭代次数、数据 seed 全部相同 |
| B | 带候选轨迹线的图像（DEBUG 层打开） | 同上 |

比较：同 seed、同赛道的闭环成绩，**以及**在隐藏地图上的成绩。

预期结论（可证伪）：
- B 组在**训练地图**上明显更好 → 说明捷径确实存在且有效；
- B 组在**隐藏地图**上崩溃 → 因为它学的是线，不是路。

**这个实验直接就是 Lesson 4「Dataset Shift」的核心素材**：学生会亲眼看到「我在训练集上开得很好，换个场景就撞」。

所以我的建议不是「禁止学生看到调试可视化」，而是：**把「训练时相机看到什么」变成一个学生自己要负责、并且可以测量的设计决定。**

## 四、如果你就是要让相机看到这些（可接受的另一条路）

完全可以，但必须显式声明 Track：

- 相机带调试叠加的提交，**只能报 Open Track**，不能报 Vision / Sensor Fusion Track；
- 规范已写明：**跨 Track 成绩不合并排名**（`03-interface-spec.md` 第 8 节）。

这样「想看得直观」和「比得公平」两件事同时成立，而且不需要任何人妥协。

## 五、实现（成本很低）

1. **静态分层**：`destination` / `sensorCone` / `RoadVectors` / `CrashEffects` → `LAYER.DEBUG`。
2. **动态开关**：`showSensors` / `showCandidates` 已存在（`scene.js:1080`），**采集时强制关闭**并在 episode `meta.json` 里记录当时的开关状态。
3. **单测**（写进 `npm run no-leak`）：
   - `sensorCamera.layers.mask` 不含 `DEBUG` 位；
   - `mainCamera.layers.mask` 含 `DEBUG` 位；
   - LiDAR 点云不依赖渲染场景（`lidar-poc` 第 6-7 项断言的浏览器版）。

### ⚠️ 一个容易搞错的细节（已实测）

- **渲染路径**检查 `object.visible`：`object.visible === false` 直接不渲染。
- **射线路径**不检查 `object.visible`（`three@0.186` `Raycaster.js:240-264`，只测 `layers`）。
- **相机与射线器的层掩码默认都只有 layer 0**。所以：
  - sensor camera 保持默认即可（看不见 layer 1）；
  - **主相机必须显式 `camera.layers.enable(DEBUG)`**，否则调试可视化对人也消失了。
  - 不要写 `layers.enableAll()` —— 那会把分层这道防线一次抹掉。

## 六、四联面板（左下角）：规格与实测参数

`_audit/jev/src/sensor-panels.js` 在左下角挂 4 个 300×168 画布，屏幕上**自上而下为 navi / bev / cam / lidar**；
四块画布之上还压着一条**平台导航信息栏**（宽 300 px，与面板列同宽，见下）：

| 面板 | 内容 | 视角与坐标 | 代价（1414×800，city，seed 42） |
|---|---|---|---|
| 信息栏 | 平台自带 `.navigation-card`：**转向图标 + "in 147 m"（到路口）｜ 小旗 + "722 m"（到终点）** | HTML/CSS，不是画布；由 `main.js` 的 `updateUI()` 每帧写值 | 0（本来就在跑） |
| navi | 2D 俯视导航图：路网 + 路线 + 终点旗 + 自车。**画布上只有左上角 NAVI 标签，没有任何文字** | 车头朝上，按整条路线包围盒自适应缩放 | 纯 2D canvas，< 1 ms |
| bev | 3D 透视鸟瞰（真实几何，不是 IPM 贴图）。**画布上只有 BEV 标签**（语义图例已删） | 视点在车后 15 m、高 11 m，FOV 48° | 复用主场景渲染；含终点方向箭头 |
| cam | 模拟器自己的 driver 相机实时渲染。**画布上只有 CAMERA 标签** | 眼高 1.27 m、前移 0.15 m、左移 0.3 m，FOV 取 `scene.camera.fov` | `readRenderTargetPixelsAsync`，320×180 回读，6.9–9.4 ms |
| lidar | 点云在倾斜轨道相机下的投影（可拖）。**画布上只有 LIDAR 标签**（颜色图例/相机参数/拖动提示三行已删，数值仍在 `stats().lidar`） | 默认俯角 50°、眼距 38 m，注视点在车前 9 m | 7–10 ms/次（10 万点，零分配手写投影） |

### navi 面板的四条硬规则

1. **车头朝上**：画布 y 轴 = 世界 z 轴（南），整块按 `-heading` 旋转 —— 与平台自带 `drawMap()` 同一套约定。实测 `heading = π`（车头朝**南**）时，路线上前方 30 m 的点投到 `(251.4, 136.7)`、自车在 `(251.4, 148.3)`：**dx = 0.00，正上方 11.6 px**。这是真旋转出来的，不是碰巧 `heading ≈ 0`。
2. **纵览全程**：缩放按整条路线的包围盒自适应（本例 453 m × 293 m → `sc = 0.4642 px/m`），不是跟车走的局部视图。
3. **不画其他车辆**：真实导航地图上没有邻车标记。只画路网、路线、终点、自车。已走过的路段画灰（`#b9c0cb`）、剩余路段画蓝（`#3e6ae1`），和真导航"走过即消耗"一致。
4. **画布上不放任何文字**（除左上角标签）：距离和转向这两条读数**不在画布里**，而在面板正上方的平台信息栏里 —— 那里本来就是全平台唯一的导航数字来源（`main.js` 的 `updateUI()` 每帧写 `#turn-icon` / `#turn-distance` / `#remaining`）。画进画布会多出一份会漂移的副本，还会把地图挤扁。`instruction` 那行英文提示**已整条去掉**（`.navigation-card strong { display: none }`）。

### 平台导航 HUD：信息栏搬到左侧，地图开关删掉，小地图隐藏

平台自带的 `.navigation-hud` 是右上角的固定容器，里面三件东西，现在各归各位：

- **`.navigation-card` → 搬到 `#sensor-panels` 列首**（navi 面板正上方）。**搬节点，不重建**：`updateUI()` 每帧往 `#turn-icon` / `#turn-distance` / `#remaining` 写值，重建一份就会出现两套数字。搬走后这些 `getElementById` 引用照样有效。
- **`#map-toggle`（地图开关按钮）→ 删除**。它的 `onclick` 是 `main.js` 初始化时绑在**这个节点自己**身上的（`:404`），全仓 grep 只有那一处引用，删节点即可。
- **`#minimap`（路线小地图）→ 继续跟随 `.navigation-hud` 一起 `display:none`**。只隐藏不删除：`drawMap()` 仍在画 `#map-canvas`、`MinimapControls` 仍持有引用，删节点会抛 `TypeError`。
  ⚠️ 判定"小地图真的没了"**不能用 `getComputedStyle(#minimap).display`** —— 祖先 `display:none` 时元素自身的 computed display 仍然是 `block`，本项目就这样误报过一次。要看 `getBoundingClientRect()` 是不是 0×0。

信息栏的样式在 `style.css` 的 `#sensor-panels .navigation-card { … }` 一段（带 id 前缀，特异性高于后面那些媒体查询里的小屏 `.navigation-card` 规则，只会被改到没写的属性）。宽度写死 300 px 与画布同宽，**并且因为它在被 `fitStack()` 缩放的整列里，缩放后仍然逐像素对齐**（实测 `|Δleft| = 0`、`|Δwidth| = 0`，均在 1 px 内）。两个读数都是 19 px / 650，比原来的 13 px / 11 px 大一档；剩余距离前面加了一面内联小旗 SVG（`flag`），用来区分"到路口"和"到终点"。

### 面板列尺寸自适应（顺手修掉一个真实遮挡 bug）

4 个面板竖排 = 4×168 + 3×6 = 690 px，从 `bottom:104px` 往上会顶到左上角 `.topbar`（y 22–70）。而面板列 `z-index: 55` 远高于 topbar 的 `z-index: 5`，**会把世界切换器整块盖住**。修法：`fitStack()` 量出"topbar 下沿 → 面板列底部"的可用高度，对整列做等比 `transform: scale()`。`transform` 只改显示尺寸、不动画布分辨率，所以面板渲染与下面的核对数据都不受影响。

**信息栏加进来之后**，`fitStack()` 的高度里多了 `barH + gap`（`barH = navBar.offsetHeight`，`offsetHeight` 不受 transform 影响，缩放状态下读也安全），否则信息栏会顶穿 topbar。1600×900 下：`total = 4×168 + 3×6 + 48 + 6 = 744`，`avail = 900 − 104 − 78 = 718` → `scale = 0.965`，信息栏顶边落在 y = 78（topbar 底边 +8 px）。字体渲染完再量一次（`document.fonts.ready`），免得首帧字体不同导致高度差几像素、把栏顶进 topbar。

### 怎么核对一张我看不见的图（可信仪器 / 已踩过的坑）

- **可信：文字清单（给 `fillText` 打桩）。** "面板上还剩哪些文字"这种问题不要靠像素猜：在页面里把 `CanvasRenderingContext2D.prototype.fillText` 包一层，按 `#sensor-panels canvas` 的序号记录每一帧的 `(文本, x, y, font)`。实测四块面板各**恰好 1 条**：`NAVI` / `BEV` / `CAMERA` / `LIDAR`，都是 `600 12px` @ `(14,20)`。删文字之前同样的桩会打出 LIDAR 的三行说明和 navi 的 `722 m` + 英文提示 —— 一读就知道有没有删干净。脚本：`_scratch/run-navbar-check.mjs`。
- **可信：画布内部 `__dbg`。** `drawNavi()` 把本帧真正用到的 `{sc, ox, oy, heading, x, z, s, rem_m, dest, ego, bbox}` 挂在 `canvas.__dbg` 上；外部脚本用**绘制时**的位姿独立反算像素坐标再和实际像素比。实测蓝线包围盒 `[43,26,252,139]` vs 独立重算 `[44.9,16,251.4,148.3]`：x 误差 ≤ 2 px；y 差 10 / 9.3 px 恰好等于终点旗（8×7 + 1×14）与自车圆盘（r=8）对路线的遮挡半径，逐项对得上。标签药丸宽 47 px = `measureText("NAVI") + 16` 精确相符。
  （`txt` 字段随英文提示一起删了；`rem_m` 保留，它仍然等于信息栏上那个数。）
- **可信：DOM 子树状态 + 区域颜色分类计数。** `display === 'none'`、矩形 0×0；小地图区域 `#f3f4f6` 底色 **22386 → 0**、路网灰 **2892 → 0**、路线蓝 **173 → 0**、墨迹 **474 → 0**；导航卡片墨迹 **643 → 0**、白玻璃亮像素 **13364 → 0**；而对照组 **topbar 墨迹 1280 → 1280、亮像素 13276 → 13276（逐像素完全相同）**。局部归零 + 邻域不变 = 确凿。
- **可信（但要控噪）：整页像素 A/B 差分。** 噪声来自 WebGL：世界画布可见时同状态连拍就有 **4667 px** 差异（bbox `[513,55,1294,357]`，集中在画面中部），把世界画布 `visibility:hidden` 后噪声底降到 **0**。控噪之后，切 HUD 显隐的差集是 **47915 / 57568 = 83% 落在 HUD 矩形内**，矩形外仅 1584 px（与噪声底同量级）；隐藏世界画布的隔离运行里，差集 bbox `[1143,9,1405,304]` 恰好等于 HUD 矩形**加上卡片投影的扩散边**（矩形外 13862 px 全是阴影）。结论：全页差分有效，**前提是先量噪声底并在同一坐标系里比较**。
- **不可信：`elementFromPoint` 命中测试。** `.navigation-hud` 整块 `pointer-events: none`，切换显隐前后四个采样点都命中 `world-canvas`。（信息栏搬进 `#sensor-panels` 后同样继承 `pointer-events:none`，实测 computed 就是 `none` —— 它不会挡住开车时的鼠标操作。）


### ⚠️ 一个代价很大的自查教训：PNG 分析的步长

`pngstats.mjs` 的 `decodePNG()` 返回 `{w, h, channels, data}`，而 colorType=2 的截图 **`channels === 3`（RGB），不是 4**。我最初写的区域统计脚本一律按 `(y*w+x)*4` 索引，于是：

1. 读的是**斜向错位的字节带**，不是矩形区域（`1414×800×4` 的"行"实际跨了 1.33 个真行，x 超过 ~1060 就会绕进下一行）；
2. 越过缓冲区末尾时 `d[k]` 静默返回 `undefined`，不会报错 —— 于是"第 4 联面板只有 1 种颜色"这种结论其实是"读到了数组之外"；
3. 最严重的后果：错位采样把"卡片 + 小地图整体消失"这件事，**误判成"页面背景渐变的 Bayer 抖动相位偏移 ±3"**，我还据此写了一整段"全页像素差不可信"的论证。修正步长后该论证被完全推翻（真实噪声底 0，差集就是 HUD 矩形本身）。

防复发：新增 `bev-poc/imgutil.mjs`，`img()` 第一件事就是断言 `data.length === w*h*channels`，并提供 `region()` / `diff()` / 颜色谓词。**所有新的 PNG 区域分析都走这个模块。**
### camera 面板曾整片发暗：根因与修法（已实测）

现象：cam 面板 42.9% 的像素近黑（L<20）、91.7% 暗于 L<60，主色是 (0,0,0)、(1,1,1)、(0,0,1) —— 不是"偏暗"，是暗部被压死。

根因：面板走的是"渲染进 `WebGLRenderTarget` 再回读"，而 **three 渲染到普通 RT 时会跳过两步**（r183 `WebGLPrograms`，逐行核对过）：

```js
// 7590-7598：色调映射只在画布 / XR 目标上生效
if ( material.toneMapped ) {
  if ( currentRenderTarget === null || currentRenderTarget.isXRRenderTarget === true ) {
    toneMapping = renderer.toneMapping;          // 普通 RT -> NoToneMapping
  }
}
// 7623：普通 RT 的输出色彩空间被写死为线性
outputColorSpace: ( currentRenderTarget === null ) ? renderer.outputColorSpace
  : ( currentRenderTarget.isXRRenderTarget === true ? currentRenderTarget.texture.colorSpace : LinearSRGBColorSpace ),
```

而本项目的 renderer 是 `outputColorSpace = SRGBColorSpace` + `ACESFilmicToneMapping` + `toneMappingExposure = 0.95`。于是回读到的 buf 是**线性且未色调映射**的，直接 `putImageData` 当 sRGB 显示 —— 线性值经 γ 一压：线性 0.05 显示成 13/255，夜景里大片线性 <0.01 就变成 0~2/255。

修法：**补一次 GPU 转换 pass**。场景先渲进 `rt`（线性），再用一个全屏 quad 的 `ShaderMaterial` 渲进 `rt2`，fragment 里做 three 同一套 `ACESFilmicToneMapping` + `sRGBTransferOETF`（数学从 bundle 里逐字抄：`rrt()`、`ACESInputMat/ACESOutputMat` 列主序、`mix(pow(c,vec3(0.41666))*1.055-vec3(0.055), c*12.92, c<=0.0031308)`），回读 `rt2`。同一套数学的 CPU 版 `toDisplay()` 保留为兜底（GPU pass 抛异常时启用）。

为什么不用 `rt.isXRRenderTarget = true` 这个更省事的开关：它会同时改变内部格式选择（bundle 12973 行 `getInternalFormat(..., isXRRenderTarget)`），而且源码里就标着 `// TODO Remove this when possible`，依赖它是脆的。

验证（同一相机、同一 320:180 宽高比，两条路径对比）：

| | 平均亮度 | p05 | p50 | p95 | 近黑占比 |
|---|---|---|---|---|---|
| 模拟器自己的画布（three 的 ACES+sRGB 路径） | 74.0 | 15 | 74 | 153 | 6.0% |
| camera 面板（补的 GPU pass） | 75.1 | 16 | 75 | 157 | 5.7% |

逐点采样 5445 个（面板像素 → RT 像素 → 画布像素），平坦区像素级相同（33↔33、34↔35）；平均亮度差 8.0 主要来自分辨率差异造成的边缘像素。面板直方图：修前最低档占 72.1%，修后 16.7%，八档全部铺开。`tCam` 修前 6.9–9.4 ms、修后 7.3–10.4 ms（CPU 版要 11.8 ms，所以只做兜底）。

### 顺带发现：主画布在加载后头两秒是 300×150

`#world-canvas` 没有 `width/height` 属性（canvas 默认就是 300×150），`scene.render()` 里虽有尺寸自纠（`scene.js:1008-1015`），但 `viewport` 初始为 0（画布加载期不可见）→ `if (!width || !height) return;` 直接返回。等 ResizeObserver 拿到真实尺寸后下一帧才 `setSize(1414, 800, false)`。实测加载后约 2 s 内 `drawingBuffer = 300×150`，之后稳定在 1414×800。**这解释了为什么早期截图里主画面偏软**；出图脚本现在会先等 `drawingBuffer` 到位再截图。摄像机面板渲在 320×180 的 RT 上，反而比这段过渡期的主画面更清晰。