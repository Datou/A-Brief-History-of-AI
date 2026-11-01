import re

with open('d:/brilliant/interactive-assignments/cnn-interactive.html', 'r', encoding='utf-8') as f:
    content = f.read()

# 1. Replace CSS
new_css = """
  <style>
    :root {
      color-scheme: light;
      --ink: #172026;
      --muted: #66737d;
      --line: #d8e0e6;
      --paper: #f6f3ec;
      --panel: #ffffff;
      --soft: #eef5f2;
      --green: #17685d;
      --blue: #285c9c;
      --red: #a54232;
      --amber: #c1841a;
      --shadow: 0 16px 40px rgba(35, 48, 55, 0.08);
    }

    * { box-sizing: border-box; }

    body {
      margin: 0;
      font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", Arial, sans-serif;
      color: var(--ink);
    }

    body.canvas-mode {
      height: 100vh;
      overflow: hidden;
      background: #d8d0c3;
    }

    button, input, select { font: inherit; }
    button { border: 0; border-radius: 6px; cursor: pointer; }
    button:disabled { cursor: not-allowed; opacity: 0.5; }

    .canvas-page {
      position: fixed;
      inset: 0;
      overflow: hidden;
      background:
        linear-gradient(90deg, rgba(35, 71, 84, 0.18) 0 4px, transparent 4px) 50% 82% / 100% 5px no-repeat,
        linear-gradient(180deg, #efece3 0%, #d8d0c3 100%);
      cursor: grab;
      user-select: none;
    }
    .canvas-page:active { cursor: grabbing; }

    .canvas-world {
      position: absolute;
      left: 0;
      top: 0;
      width: 4560px;
      height: 1120px;
      transform-origin: 0 0;
      will-change: transform;
    }

    .table-shadow {
      position: absolute;
      left: 120px;
      right: 110px;
      bottom: 70px;
      height: 28px;
      background: radial-gradient(ellipse at center, rgba(45, 49, 47, 0.18), transparent 68%);
      pointer-events: none;
    }

    .canvas-tools {
      position: fixed;
      left: 18px;
      bottom: 18px;
      z-index: 30;
      display: flex;
      gap: 8px;
      padding: 8px;
      background: rgba(255, 255, 255, 0.9);
      border: 1px solid var(--line);
      border-radius: 8px;
      box-shadow: var(--shadow);
    }
    .canvas-tools button {
      min-width: 42px;
      min-height: 34px;
      color: var(--ink);
      background: #edf1f4;
      border: 1px solid var(--line);
      font-weight: 800;
    }

    .canvas-title {
      position: fixed;
      left: 18px;
      top: 16px;
      z-index: 25;
      width: max-content;
      padding: 12px 14px;
      color: #fff;
      background: rgba(21, 63, 74, 0.94);
      border-radius: 8px;
      box-shadow: var(--shadow);
      pointer-events: auto;
    }
    .canvas-title a { color: #d8edf0; text-decoration: none; font-size: 12px; }
    .canvas-title h1 { margin: 3px 0 0; font-size: 16px; }

    .training-panel {
      position: fixed;
      left: 18px;
      top: 90px;
      bottom: 70px;
      z-index: 20;
      width: 360px;
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      box-shadow: var(--shadow);
      display: flex;
      flex-direction: column;
      pointer-events: auto;
    }

    .panel-head {
      padding: 14px 16px;
      border-bottom: 1px solid var(--line);
      flex-shrink: 0;
    }
    .panel-head h2 { margin: 0; font-size: 16px; }

    .panel-body {
      padding: 16px;
      display: flex;
      flex-direction: column;
      gap: 16px;
      flex: 1;
      overflow-y: auto;
    }

    .label-grid {
      display: grid;
      grid-template-columns: repeat(5, 1fr);
      gap: 7px;
    }
    .label-btn {
      min-height: 34px;
      color: var(--ink);
      background: #edf2f5;
      border: 1px solid #d4dde4;
      font-weight: bold;
    }
    .label-btn.active {
      color: #fff;
      background: var(--green);
      border-color: var(--green);
    }

    .samples {
      display: grid;
      grid-template-columns: repeat(5, 1fr);
      gap: 6px;
    }
    .digit-bucket {
      min-width: 0;
      padding: 6px;
      background: #f8fafb;
      border: 1px solid var(--line);
      border-radius: 6px;
      cursor: pointer;
    }
    .digit-bucket.active {
      border-color: var(--green);
      box-shadow: inset 0 0 0 2px rgba(23, 104, 93, 0.24);
      background: #f2faf7;
    }
    .digit-bucket strong {
      display: flex;
      justify-content: space-between;
      margin-bottom: 4px;
      font-size: 12px;
    }
    .mini-list {
      display: flex;
      gap: 4px;
      flex-wrap: wrap;
    }
    .thumb {
      width: 24px;
      height: 24px;
      image-rendering: pixelated;
      background: #fff;
      border: 1px solid #d4dde4;
      border-radius: 3px;
    }
    .thumb-wrap {
      position: relative;
      width: 24px;
      height: 24px;
    }
    .delete-sample {
      position: absolute;
      top: -5px;
      right: -5px;
      width: 14px;
      height: 14px;
      padding: 0;
      color: #fff;
      background: var(--red);
      border: 1px solid #fff;
      border-radius: 50%;
      font-size: 10px;
      line-height: 12px;
      display: flex;
      align-items: center;
      justify-content: center;
    }

    .dataset-actions {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 8px;
    }
    .dataset-actions .full { grid-column: 1 / -1; }

    .primary { min-height: 36px; color: #fff; background: var(--green); font-weight: bold; }
    .secondary { min-height: 36px; color: var(--ink); background: #edf2f5; border: 1px solid #d4dde4; }
    .danger { min-height: 36px; color: #fff; background: var(--red); }

    .stats {
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      gap: 8px;
    }
    .stat {
      padding: 8px;
      background: #f7f9fa;
      border: 1px solid var(--line);
      border-radius: 6px;
    }
    .stat span { display: block; color: var(--muted); font-size: 11px; }
    .stat strong { font-size: 18px; line-height: 1.2; }

    .train-settings {
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    label { display: block; color: var(--muted); font-size: 12px; }
    input[type="range"] { width: 100%; accent-color: var(--green); margin-top: 4px; }

    .chart-box {
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 10px;
      background: #fff;
    }
    .chart-box h3 { margin: 0 0 6px; font-size: 13px; }
    .chart { width: 100%; height: 100px; display: block; }
    .legend { display: flex; gap: 8px; font-size: 11px; color: var(--muted); margin-top: 4px;}
    .legend i { display: inline-block; width: 12px; height: 3px; margin-right: 4px; vertical-align: middle; background: var(--red); }
    .legend .test i { background: var(--blue); }

    .status {
      padding: 10px;
      background: var(--soft);
      border-left: 3px solid var(--green);
      border-radius: 4px;
      font-size: 12px;
      color: var(--muted);
      line-height: 1.5;
    }

    .cnn-scene {
      position: absolute;
      left: 100px;
      top: 150px;
      display: flex;
      align-items: flex-start;
      gap: 30px;
    }

    .draw-card {
      background: #fff;
      border: 1px solid var(--line);
      border-radius: 12px;
      padding: 16px;
      box-shadow: 0 12px 24px rgba(0,0,0,0.06);
      display: flex;
      flex-direction: column;
      gap: 12px;
      width: max-content;
      z-index: 5;
      position: relative;
    }

    #drawCanvas {
      width: 280px;
      height: 280px;
      background: #e4e8eb;
      border: 2px solid #172026;
      image-rendering: pixelated;
      touch-action: none;
      cursor: crosshair;
    }

    .draw-controls {
      display: flex;
      justify-content: space-between;
      align-items: center;
    }

    .draw-status {
      font-size: 14px;
      color: var(--muted);
    }
    .draw-status strong {
      font-size: 24px;
      color: var(--ink);
      font-weight: 800;
      margin-left: 6px;
    }

    #networkSvg {
      width: 1300px;
      height: 600px;
      z-index: 4;
    }

  </style>
"""

content = re.sub(r'<style>.*?</style>', new_css, content, flags=re.DOTALL)

# 2. Replace HTML Body
new_html = """
<body class="canvas-mode canvas-assignment cnn-assignment">
  <div class="canvas-page" id="canvasPage" aria-label="可缩放CNN画布">
    <div class="canvas-world" id="canvasWorld">
      <div class="table-shadow"></div>
      
      <div class="cnn-scene">
        <div class="draw-card">
          <canvas id="drawCanvas" width="280" height="280" aria-label="手写数字画布"></canvas>
          <div class="draw-controls">
            <button class="secondary" id="clearCanvas">清空画布</button>
            <div class="draw-status">预测结果: <strong id="topGuess">-</strong></div>
          </div>
        </div>
        
        <svg id="networkSvg" viewBox="0 0 1160 680" role="img" aria-label="CNN 网络结构图"></svg>
      </div>
    </div>
  </div>

  <header class="canvas-title">
    <a href="../index.html">返回课程页</a>
    <h1>手写数字 CNN 互动训练</h1>
  </header>

  <div class="canvas-tools" aria-label="画布缩放控制">
    <button type="button" id="zoomOutBtn">-</button>
    <button type="button" id="zoomResetBtn">1:1</button>
    <button type="button" id="zoomInBtn">+</button>
  </div>

  <aside class="training-panel">
    <div class="panel-head">
      <h2>数据集与训练</h2>
    </div>
    <div class="panel-body">
      <div class="status" id="statusText">先选择一个标签，再在画布上写数字加入数据集。</div>
      
      <div class="label-grid" id="labelGrid" aria-label="数字标签"></div>
      <div class="samples" id="sampleBuckets"></div>
      
      <div class="dataset-actions">
        <button class="primary full" id="addSample">加入数据集</button>
        <button class="secondary" id="addVariants">+5 扰动</button>
        <button class="danger" id="resetData">重置</button>
      </div>

      <div class="stats">
        <div class="stat"><span>样本数</span><strong id="sampleCount">0</strong></div>
        <div class="stat"><span>类别数</span><strong id="classCount">0</strong></div>
      </div>

      <div class="train-settings">
        <label>训练轮数 <strong id="epochLabel">18</strong>
          <input type="range" id="epochs" min="5" max="40" value="18">
        </label>
        <label>增强倍数 <strong id="augmentLabel">8</strong>
          <input type="range" id="augment" min="2" max="16" value="8">
        </label>
        <label>测试集 <strong id="testSplitLabel">25%</strong>
          <input type="range" id="testSplit" min="10" max="40" value="25">
        </label>
      </div>
      
      <button class="primary full" id="trainBtn" disabled>开始训练</button>

      <div class="chart-box">
        <h3>Loss</h3>
        <canvas class="chart" id="lossChart" width="300" height="100"></canvas>
        <div class="legend"><span><i></i>Train</span><span class="test"><i></i>Test</span></div>
      </div>
      <div class="chart-box">
        <h3>Accuracy</h3>
        <canvas class="chart" id="accChart" width="300" height="100"></canvas>
        <div class="legend"><span><i></i>Train</span><span class="test"><i></i>Test</span></div>
      </div>
    </div>
  </aside>
"""

content = re.sub(r'<body class="canvas-assignment cnn-assignment">.*?</section>\s*</main>', new_html, content, flags=re.DOTALL)

# Remove inputBridgeSvg related code
content = content.replace('const inputBridgeSvg = document.getElementById("inputBridgeSvg");', '')
content = content.replace('requestAnimationFrame(drawInputBridge);', '')
content = content.replace('if (activeTab === "infer") requestAnimationFrame(drawInputBridge);', '')
content = re.sub(r'function drawInputBridge\(\) \{.*?\n    \}', '', content, flags=re.DOTALL)
content = re.sub(r'const tabButtons = \[\.\.\.document\.querySelectorAll\("\.tab-btn"\)\];.*?const workbench = document\.querySelector\("\.workbench"\);', '', content, flags=re.DOTALL)
content = re.sub(r'function switchTab\(tabName\) \{.*?\n    \}', '', content, flags=re.DOTALL)
content = re.sub(r'tabButtons\.forEach\(\(button\) => \{.*?\}\);', '', content, flags=re.DOTALL)
content = content.replace('let activeTab = "annotate";', '')
content = content.replace('const networkStatus = document.getElementById("networkStatus");', '')

# Replace dataset render for max 2 thumbs (to save space)
new_render_dataset = """
    function renderDataset() {
      const counts = Array(10).fill(0);
      for (const item of dataset) counts[item.label] += 1;
      for (let digit = 0; digit < 10; digit += 1) {
        sampleBuckets.children[digit]?.classList.toggle("active", digit === selectedLabel);
        document.getElementById(`count-${digit}`).textContent = counts[digit];
        const thumbs = document.getElementById(`thumbs-${digit}`);
        thumbs.innerHTML = "";
        dataset.map((item, index) => ({ ...item, index })).filter((item) => item.label === digit).slice(-2).forEach((item) => {
          const wrap = document.createElement("div");
          wrap.className = "thumb-wrap";
          const c = document.createElement("canvas");
          c.width = 24;
          c.height = 24;
          c.className = "thumb";
          drawPixels(c, item.pixels);
          const del = document.createElement("button");
          del.className = "delete-sample";
          del.type = "button";
          del.title = `删除`;
          del.textContent = "×";
          del.addEventListener("click", () => {
            dataset.splice(item.index, 1);
            renderDataset();
            statusText.textContent = `已删除一个标签 ${digit} 的样本。`;
          });
          wrap.appendChild(c);
          wrap.appendChild(del);
          thumbs.appendChild(wrap);
        });
      }
      sampleCount.textContent = dataset.length;
      classCount.textContent = counts.filter(Boolean).length;
      trainBtn.disabled = training || !canTrain();
    }
"""
content = re.sub(r'function renderDataset\(\) \{.*?\n    \}', new_render_dataset, content, flags=re.DOTALL)

# Inject canvas zoom/pan code at the beginning of script
canvas_code = """
    // --- Canvas Pan/Zoom Logic ---
    const canvasPage = document.getElementById("canvasPage");
    const canvasWorld = document.getElementById("canvasWorld");
    const zoomOutBtn = document.getElementById("zoomOutBtn");
    const zoomResetBtn = document.getElementById("zoomResetBtn");
    const zoomInBtn = document.getElementById("zoomInBtn");

    let canvasState = { x: 380, y: 100, scale: 0.8, dragging: false, startX: 0, startY: 0, originX: 0, originY: 0 };

    function applyTransform() {
      canvasWorld.style.transform = `translate(${canvasState.x}px, ${canvasState.y}px) scale(${canvasState.scale})`;
    }

    function zoom(delta, clientX, clientY) {
      const rect = canvasPage.getBoundingClientRect();
      const cx = clientX != null ? clientX : rect.width / 2;
      const cy = clientY != null ? clientY : rect.height / 2;
      const oldScale = canvasState.scale;
      canvasState.scale = Math.max(0.2, Math.min(3, canvasState.scale * delta));
      const ratio = canvasState.scale / oldScale;
      canvasState.x = cx - (cx - canvasState.x) * ratio;
      canvasState.y = cy - (cy - canvasState.y) * ratio;
      applyTransform();
    }

    zoomOutBtn.addEventListener("click", () => zoom(1 / 1.25));
    zoomInBtn.addEventListener("click", () => zoom(1.25));
    zoomResetBtn.addEventListener("click", () => {
      canvasState.scale = 0.8;
      canvasState.x = 380;
      canvasState.y = 100;
      applyTransform();
    });

    canvasPage.addEventListener("wheel", (event) => {
      event.preventDefault();
      zoom(event.deltaY > 0 ? 1 / 1.15 : 1.15, event.clientX, event.clientY);
    }, { passive: false });

    canvasPage.addEventListener("pointerdown", (event) => {
      if (event.target !== canvasPage && event.target !== canvasWorld) return;
      canvasState.dragging = true;
      canvasState.startX = event.clientX;
      canvasState.startY = event.clientY;
      canvasState.originX = canvasState.x;
      canvasState.originY = canvasState.y;
      canvasPage.setPointerCapture(event.pointerId);
    });

    canvasPage.addEventListener("pointermove", (event) => {
      if (!canvasState.dragging) return;
      canvasState.x = canvasState.originX + (event.clientX - canvasState.startX);
      canvasState.y = canvasState.originY + (event.clientY - canvasState.startY);
      applyTransform();
    });

    canvasPage.addEventListener("pointerup", () => canvasState.dragging = false);
    canvasPage.addEventListener("pointercancel", () => canvasState.dragging = false);
    
    applyTransform();
    // --- End Canvas Logic ---

"""
content = content.replace('const canvas = document.getElementById("drawCanvas");', canvas_code + '\n    const canvas = document.getElementById("drawCanvas");')

# Remove networkStatus textContent update in drawNetwork
content = re.sub(r'networkStatus\.textContent = .*?;', '', content)

with open('d:/brilliant/interactive-assignments/cnn-interactive.html', 'w', encoding='utf-8') as f:
    f.write(content)
