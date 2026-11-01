# 项目拆分说明

## 新的文件结构

现在项目已经拆分为以下部分：

### 核心文件
- **content.md** - Markdown 格式的课程内容（可方便编辑）
- **index-md.html** - HTML 渲染器（读取 markdown 文件并渲染成网页）
- **styles.css** - 样式文件（保持不变）

### 原始文件（备份）
- **index.html** - 原始 HTML 文件（备份）
- **index - 副本.html** - 原始副本文件

## 如何使用

1. **编辑内容**：直接编辑 `content.md` 文件，使用标准 Markdown 语法
2. **查看效果**：在浏览器中打开 `index-md.html` 文件
3. **发布**：将 `index-md.html` 重命名为 `index.html`（如果需要）

## 优势

✅ **易于编辑** - Markdown 格式比 HTML 简洁得多  
✅ **内容与表现分离** - 修改内容无需改动 HTML 结构  
✅ **版本控制友好** - Markdown 更容易进行 diff 和版本管理  
✅ **可重用** - 同一个 content.md 可以生成多种格式（HTML、PDF、Word 等）  

## 工作流程

```
编辑 content.md 
    ↓
在浏览器打开 index-md.html 预览
    ↓
满意后保存
    ↓
可选：生成其他格式（PDF、Word 等）
```

## 技术细节

- **Markdown 解析器**：使用 [marked.js](https://cdn.jsdelivr.net/npm/marked/marked.min.js)（CDN 加载）
- **HTML 清理**：使用 [DOMPurify](https://cdn.jsdelivr.net/npm/dompurify/dist/purify.min.js)（安全处理 HTML）
- **样式**：继承原有的 `styles.css`

## Markdown 语法快速参考

```markdown
# 一级标题
## 二级标题
### 三级标题

**粗体文字**
*斜体文字*

- 列表项 1
- 列表项 2

1. 有序项 1
2. 有序项 2

| 列 1 | 列 2 |
|-----|-----|
| 值 1 | 值 2 |

[链接文字](https://url.com)

> 引用文字

`代码片段`

```代码块```
```

## 常见编辑场景

### 添加新章节
在 `content.md` 中添加：
```markdown
## 新章节标题

新章节内容...
```

### 添加表格
```markdown
| 列 1 | 列 2 | 列 3 |
|-----|-----|-----|
| A   | B   | C   |
```

### 添加链接
```markdown
[链接文字](https://example.com)
```

### 添加代码块
````markdown
```python
print("Hello World")
```
````

## 可能的后续改进

- 添加搜索功能
- 支持自动生成目录
- 添加暗黑模式
- 支持评论和笔记
- 导出为 PDF

## 问题排查

**打开 index-md.html 显示"正在加载内容..."？**
- 检查 content.md 是否与 index-md.html 在同一目录
- 检查浏览器控制台（F12）是否有错误信息

**Markdown 样式看起来不对？**
- 清空浏览器缓存
- 检查 styles.css 是否完整

**某些链接无法打开？**
- 确认链接地址正确
- 外部链接会在新标签页打开

---

祝编辑愉快！🎉
