import fs from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";

const workspace = "D:/gx/AI/AI-infra";
const sourcePath = "C:/Users/zlst/Desktop/Transformer Attention 完整计算过程详解.md";
const outputPath = path.join(workspace, "transformer-attention-complete.html");
const markedPath =
  "C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1112-737-0_26.1112.737.0_x64__3k8sg7r9htsxt/dependencies/node/node_modules/marked/lib/marked.esm.js";

const { marked } = await import(pathToFileURL(markedPath).href);

const escapeHtml = (value) =>
  String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");

let markdown = await fs.readFile(sourcePath, "utf8");
markdown = markdown.replace(/^# .+\r?\n+/, "").replace(/^---\r?\n/, "");

const normalizeHeadingDepth = (value) => {
  let inFence = false;
  return value
    .split(/\r?\n/)
    .map((line) => {
      if (/^```/.test(line.trim())) {
        inFence = !inFence;
        return line;
      }
      if (inFence) return line;
      if (/^##\s+十四、/.test(line)) return line;
      if (/^##\s+/.test(line)) return `#${line}`;
      if (/^#\s+/.test(line)) return `#${line}`;
      return line;
    })
    .join("\n");
};

markdown = normalizeHeadingDepth(markdown);

const customHtmlStore = [];
const storeHtml = (html) => {
  const token = `CUSTOMHTMLTOKEN${customHtmlStore.length}`;
  customHtmlStore.push({ token, html });
  return token;
};

const replacePlainBlock = (start, end, html) => {
  const escapeRegex = (value) =>
    value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const pattern = new RegExp(
    `${escapeRegex(start)}[\\s\\S]*?(?=${escapeRegex(end)})`,
  );
  if (!pattern.test(markdown)) {
    throw new Error(`Unable to find custom block starting with: ${start}`);
  }
  markdown = markdown.replace(pattern, `${storeHtml(html)}\n\n`);
};

const flowStep = (index, title, detail = "") => `
  <div class="flow-step">
    <span class="flow-index">${index}</span>
    <strong>${title}</strong>
    ${detail ? `<small>${detail}</small>` : ""}
  </div>`;

replacePlainBlock(
  "输入 Token Embedding",
  "整个计算可以浓缩成一个公式：",
  `<div class="visual-card flow-card">
    <div class="visual-title">Scaled Dot-Product Attention 数据流</div>
    <div class="flow-track attention-flow">
      ${flowStep("01", "Token Embedding", "输入序列变成向量")}
      ${flowStep("02", "Q / K / V", "三组线性投影")}
      ${flowStep("03", "QKᵀ", "Token 相关性分数")}
      ${flowStep("04", "缩放", "除以 √dₖ")}
      ${flowStep("05", "Mask", "屏蔽未来位置")}
      ${flowStep("06", "Softmax", "归一化为权重")}
      ${flowStep("07", "A × V", "加权聚合信息")}
      ${flowStep("08", "Attention 输出", "上下文向量")}
    </div>
  </div>`,
);

replacePlainBlock(
  "注意力权重可视化",
  "例如：",
  `<div class="visual-card heatmap-card">
    <div class="visual-title">注意力权重矩阵 A</div>
    <div class="heatmap-axis">
      <span class="axis-corner">Q / K</span>
      <span>我</span><span>喜欢</span><span>苹果</span>
    </div>
    <div class="heatmap-grid">
      <span class="heatmap-row-label">我</span>
      <span class="heat-cell heat-4">42.23%</span>
      <span class="heat-cell heat-2">15.54%</span>
      <span class="heat-cell heat-4">42.23%</span>
      <span class="heatmap-row-label">喜欢</span>
      <span class="heat-cell heat-1">1.59%</span>
      <span class="heat-cell heat-5">86.68%</span>
      <span class="heat-cell heat-2">11.73%</span>
      <span class="heatmap-row-label">苹果</span>
      <span class="heat-cell heat-2">15.54%</span>
      <span class="heat-cell heat-4">42.23%</span>
      <span class="heat-cell heat-4">42.23%</span>
    </div>
    <div class="heatmap-note">每一行表示一个 Token 对其他 Token 的关注程度，行内权重之和为 100%。</div>
  </div>`,
);

replacePlainBlock(
  "不同 Attention Head 的示意",
  "这是帮助理解的假设示意",
  `<div class="visual-card">
    <div class="visual-title">多头注意力：不同 Head 关注不同关系</div>
    <div class="head-grid">
      <article class="head-card head-card-a">
        <span class="head-number">HEAD 01</span>
        <h4>语义关联</h4>
        <p>尝试学习「它」和「苹果」之间的指代与语义联系。</p>
        <div class="head-token-pair"><span>它</span><b>→</b><span>苹果</span></div>
      </article>
      <article class="head-card head-card-b">
        <span class="head-number">HEAD 02</span>
        <h4>语法关系</h4>
        <p>尝试学习主语、谓语、宾语等句法结构。</p>
        <div class="head-token-pair"><span>放</span><b>→</b><span>小明</span></div>
      </article>
      <article class="head-card head-card-c">
        <span class="head-number">HEAD 03</span>
        <h4>位置关系</h4>
        <p>尝试学习「苹果」和「桌子上」的位置联系。</p>
        <div class="head-token-pair"><span>放在</span><b>→</b><span>桌子上</span></div>
      </article>
    </div>
  </div>`,
);

replacePlainBlock(
  "输入 X\n\nRMSNorm",
  "Attention 输出经过残差连接后",
  `<div class="visual-card flow-card">
    <div class="visual-title">现代 Decoder-only Transformer Block（Pre-Norm）</div>
    <div class="flow-track block-flow">
      ${flowStep("01", "输入 X")}
      ${flowStep("02", "RMSNorm")}
      ${flowStep("03", "Multi-Head Attention")}
      ${flowStep("04", "Residual Add")}
      ${flowStep("05", "RMSNorm")}
      ${flowStep("06", "MLP / FFN")}
      ${flowStep("07", "Residual Add")}
      ${flowStep("08", "Block 输出")}
    </div>
  </div>`,
);

replacePlainBlock(
  "GQA：8 个 Query Head，共享 2 组 KV Head",
  "GQA 的核心优势：",
  `<div class="visual-card gqa-card">
    <div class="visual-title">GQA：8 个 Query Head 共享 2 组 KV Head</div>
    <div class="gqa-layout">
      <div class="gqa-queries">
        ${["Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7", "Q8"]
          .map((label) => `<span>${label}</span>`)
          .join("")}
      </div>
      <div class="gqa-links" aria-hidden="true"><span>↘</span><span>↙</span></div>
      <div class="gqa-groups">
        <div><strong>KV 组 1</strong><span>K1 · V1</span><small>Q1～Q4 共享</small></div>
        <div><strong>KV 组 2</strong><span>K2 · V2</span><small>Q5～Q8 共享</small></div>
      </div>
    </div>
  </div>`,
);

replacePlainBlock(
  "Decode 阶段的 KV Cache",
  "为什么不缓存 Q？",
  `<div class="visual-card cache-card">
    <div class="visual-title">Decode 阶段：复用历史 K / V，只计算新 Token</div>
    <div class="cache-layout">
      <div class="cache-node cache-history">
        <span class="node-kicker">历史 Token</span>
        <strong>我 · 喜欢 · 苹果</strong>
        <small>K Cache + V Cache 可直接复用</small>
      </div>
      <div class="cache-arrow">→</div>
      <div class="cache-node cache-current">
        <span class="node-kicker">当前新 Token</span>
        <strong>计算新的 Q、K、V</strong>
        <small>新 Q 与全部 K 匹配</small>
      </div>
      <div class="cache-arrow">→</div>
      <div class="cache-node cache-output">
        <span class="node-kicker">Attention 输出</span>
        <strong>加权汇总全部 V</strong>
        <small>历史 V + 新 V</small>
      </div>
    </div>
  </div>`,
);

replacePlainBlock(
  "Token Embedding + Position Information",
  "### 最需要掌握的 6 个知识点",
  `<div class="visual-card summary-card">
    <div class="visual-title">Attention 完整计算链</div>
    <div class="summary-pipeline">
      <div><span>01</span><strong>Embedding</strong><small>Token + Position</small></div>
      <div><span>02</span><strong>Q / K / V</strong><small>线性投影</small></div>
      <div><span>03</span><strong>RoPE</strong><small>旋转位置编码</small></div>
      <div><span>04</span><strong>QKᵀ / √dₖ</strong><small>相似度与缩放</small></div>
      <div><span>05</span><strong>Mask + Softmax</strong><small>注意力权重</small></div>
      <div><span>06</span><strong>A × V</strong><small>上下文聚合</small></div>
      <div><span>07</span><strong>Concat + Wᴼ</strong><small>多头融合</small></div>
      <div><span>08</span><strong>Output</strong><small>Attention 输出</small></div>
    </div>
  </div>`,
);

replacePlainBlock(
  "Attention 理解测试",
  "下一步最值得深入学习的是 FlashAttention",
  `<section class="quiz" data-quiz>
    <div class="quiz-header">
      <div>
        <span class="quiz-kicker">KNOWLEDGE CHECK</span>
        <h3>Attention 理解测试</h3>
      </div>
      <div class="quiz-score"><strong data-quiz-count>0</strong><span>/ 4 已作答</span></div>
    </div>
    <div class="quiz-question" data-correct="1">
      <p><span>01</span>Q、K、V 分别通过什么方式产生？</p>
      <label><input type="radio" name="q1" value="0"><span>通过 Softmax 计算产生</span></label>
      <label><input type="radio" name="q1" value="1"><span>输入 Embedding 分别经过三个线性投影产生</span></label>
      <label><input type="radio" name="q1" value="2"><span>直接由 Tokenizer 生成</span></label>
    </div>
    <div class="quiz-question" data-correct="1">
      <p><span>02</span>为什么计算 QKᵀ 后要除以 √dₖ？</p>
      <label><input type="radio" name="q2" value="0"><span>减少矩阵维度</span></label>
      <label><input type="radio" name="q2" value="1"><span>防止分数过大导致 Softmax 饱和</span></label>
      <label><input type="radio" name="q2" value="2"><span>增加 Token 数量</span></label>
    </div>
    <div class="quiz-question" data-correct="0">
      <p><span>03</span>Softmax 在 Attention 中主要起什么作用？</p>
      <label><input type="radio" name="q3" value="0"><span>把相关性分数转换为归一化注意力权重</span></label>
      <label><input type="radio" name="q3" value="1"><span>生成新的 Embedding</span></label>
      <label><input type="radio" name="q3" value="2"><span>计算模型的参数量</span></label>
    </div>
    <div class="quiz-question" data-correct="1">
      <p><span>04</span>为什么 KV Cache 不需要缓存历史 Q？</p>
      <label><input type="radio" name="q4" value="0"><span>Q 不参与 Attention</span></label>
      <label><input type="radio" name="q4" value="1"><span>生成新 Token 时只需要新 Q 与历史 K 匹配</span></label>
      <label><input type="radio" name="q4" value="2"><span>Q 是固定不变的模型参数</span></label>
    </div>
    <div class="quiz-actions">
      <button type="button" class="quiz-submit" data-quiz-submit>提交答案</button>
      <button type="button" class="quiz-reset" data-quiz-reset>重新作答</button>
      <p data-quiz-result aria-live="polite"></p>
    </div>
  </section>`,
);

const mathStore = [];
markdown = markdown.replace(/\\\[([\s\S]*?)\\\]/g, (_, expression) => {
  const token = `MATHBLOCKTOKEN${mathStore.length}`;
  mathStore.push({
    token,
    label: `\\[${expression}\\]`,
    html: `<div class="math-display">\\[${escapeHtml(expression)}\\]</div>`,
  });
  return token;
});

markdown = markdown.replace(/\\\(([\s\S]*?)\\\)/g, (_, expression) => {
  const token = `MATHINLINETOKEN${mathStore.length}`;
  mathStore.push({
    token,
    label: `\\(${expression}\\)`,
    html: `<span class="math-inline">\\(${escapeHtml(expression)}\\)</span>`,
  });
  return token;
});

const restoreMath = (value) =>
  mathStore.reduce(
    (result, item) => result.replaceAll(item.token, item.label),
    value,
  );

const headings = [];
let inFence = false;

for (const line of markdown.split(/\r?\n/)) {
  if (/^```/.test(line.trim())) {
    inFence = !inFence;
    continue;
  }
  if (inFence) continue;

  const match = line.match(/^(#{2,3})\s+(.+)$/);
  if (match) {
    headings.push({
      depth: match[1].length,
      label: restoreMath(match[2].trim()),
      id: `section-${headings.length + 1}`,
    });
  }
}

let headingCursor = 0;

const inferCodeLanguage = (text, declaredLanguage) => {
  if (declaredLanguage) return declaredLanguage;
  if (
    /^\s*(import torch|import math|class SelfAttention|def forward)/m.test(
      text,
    )
  ) {
    return "python";
  }
  return "text";
};

const renderer = {
  heading({ tokens, depth }) {
    const inner = this.parser.parseInline(tokens);

    if (depth === 2 || depth === 3) {
      const current = headings[headingCursor++];
      return `<h${depth} id="${current.id}"><a class="heading-anchor" href="#${current.id}" aria-label="链接到本节">#</a>${inner}</h${depth}>`;
    }

    return `<h${depth}>${inner}</h${depth}>`;
  },

  code({ text, lang }) {
    const language = inferCodeLanguage(
      text,
      (lang || "").trim().toLowerCase(),
    );

    if (language === "mermaid") {
      return `
        <figure class="diagram-shell" data-diagram>
          <div class="diagram-toolbar">
            <span class="diagram-kicker"><span class="status-dot"></span>结构图</span>
            <span class="diagram-actions">
              <button class="quiet-button" type="button" data-copy-diagram>复制源码</button>
              <button class="quiet-button" type="button" data-zoom-diagram>放大</button>
            </span>
          </div>
          <pre class="mermaid">${escapeHtml(text)}</pre>
          <details class="diagram-source">
            <summary>查看 Mermaid 源码</summary>
            <pre><code class="language-mermaid">${escapeHtml(text)}</code></pre>
          </details>
          <figcaption class="diagram-caption">结构图</figcaption>
        </figure>`;
    }

    const label = language || "text";
    return `
      <div class="code-shell">
        <div class="code-toolbar">
          <span>${escapeHtml(label)}</span>
          <button class="quiet-button" type="button" data-copy-code>复制</button>
        </div>
        <pre><code class="language-${escapeHtml(label)}">${escapeHtml(text)}</code></pre>
      </div>`;
  },

  blockquote({ tokens }) {
    return `<blockquote>${this.parser.parse(tokens)}</blockquote>`;
  },

  table(token) {
    let header = "";
    let rows = "";

    for (const cell of token.header) {
      header += `<th>${this.parser.parseInline(cell.tokens)}</th>`;
    }

    for (const row of token.rows) {
      rows += "<tr>";
      for (const cell of row) {
        rows += `<td>${this.parser.parseInline(cell.tokens)}</td>`;
      }
      rows += "</tr>";
    }

    return `<div class="table-wrap"><table><thead><tr>${header}</tr></thead><tbody>${rows}</tbody></table></div>`;
  },
};

marked.use({ renderer, gfm: true, breaks: false });
let bodyHtml = marked.parse(markdown);

for (const item of customHtmlStore) {
  bodyHtml = bodyHtml.replace(
    new RegExp(`<p>\\s*${item.token}\\s*</p>`, "g"),
    item.html,
  );
  bodyHtml = bodyHtml.replaceAll(item.token, item.html);
}

for (const item of mathStore) {
  bodyHtml = bodyHtml.replace(
    new RegExp(`<p>\\s*${item.token}\\s*</p>`, "g"),
    item.html,
  );
  bodyHtml = bodyHtml.replaceAll(item.token, item.html);
}

const tocGroups = [];
let currentGroup = null;

for (const heading of headings) {
  if (heading.depth === 2) {
    currentGroup = { ...heading, children: [] };
    tocGroups.push(currentGroup);
  } else if (currentGroup) {
    currentGroup.children.push(heading);
  }
}

const tocHtml = tocGroups
  .map(
    (group) => `
      <div class="toc-group">
        <a class="toc-link toc-level-2" href="#${group.id}">${escapeHtml(group.label)}</a>
        ${
          group.children.length
            ? `<div class="toc-children">${group.children
                .map(
                  (child) =>
                    `<a class="toc-link toc-level-3" href="#${child.id}">${escapeHtml(child.label)}</a>`,
                )
                .join("")}</div>`
            : ""
        }
      </div>`,
  )
  .join("");

const html = `<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <meta name="description" content="Transformer Attention 完整计算过程详解：从 Q、K、V 投影、缩放点积注意力到 Multi-Head、GQA 与 KV Cache。">
  <meta name="color-scheme" content="light dark">
  <title>Transformer Attention 完整计算过程详解</title>
  <style>
    :root {
      --bg: #f3f5f0;
      --paper: #fdfdfb;
      --paper-raised: #ffffff;
      --ink: #17201c;
      --ink-soft: #35423c;
      --muted: #68766f;
      --line: #d7ded8;
      --line-strong: #bdc9c1;
      --green: #1f6b58;
      --green-soft: #e7f0eb;
      --green-deep: #154d40;
      --orange: #bd603b;
      --orange-soft: #f7e9e1;
      --code-bg: #15211d;
      --code-ink: #e7f0eb;
      --shadow: 0 14px 42px rgba(25, 44, 36, 0.08);
      --sans: "PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC", sans-serif;
      --serif: "Iowan Old Style", "Noto Serif CJK SC", "Songti SC", serif;
      --mono: "Cascadia Code", "SFMono-Regular", Consolas, monospace;
      --sidebar-width: 286px;
      --content-width: 920px;
    }

    * {
      box-sizing: border-box;
    }

    html {
      scroll-behavior: smooth;
      scroll-padding-top: 28px;
    }

    body {
      margin: 0;
      background: var(--bg);
      color: var(--ink);
      font-family: var(--sans);
      font-size: 17px;
      line-height: 1.9;
      text-rendering: optimizeLegibility;
    }

    ::selection {
      background: var(--green);
      color: #fff;
    }

    a {
      color: var(--green);
      text-decoration-thickness: 1px;
      text-underline-offset: 3px;
    }

    button {
      font: inherit;
    }

    button:focus-visible,
    a:focus-visible,
    summary:focus-visible {
      outline: 2px solid var(--orange);
      outline-offset: 3px;
    }

    .reading-progress {
      position: fixed;
      inset: 0 0 auto;
      z-index: 80;
      height: 3px;
      background: transparent;
      pointer-events: none;
    }

    .reading-progress span {
      display: block;
      width: 0;
      height: 100%;
      background: var(--orange);
    }

    .shell {
      display: grid;
      grid-template-columns: var(--sidebar-width) minmax(0, 1fr);
      max-width: 1480px;
      min-height: 100vh;
      margin: 0 auto;
    }

    .sidebar {
      position: sticky;
      top: 0;
      z-index: 40;
      display: flex;
      flex-direction: column;
      height: 100vh;
      padding: 28px 22px 24px;
      overflow-y: auto;
      background: var(--paper);
      border-right: 1px solid var(--line);
    }

    .brand {
      display: flex;
      gap: 12px;
      align-items: center;
      padding: 0 8px 22px;
      border-bottom: 1px solid var(--line);
    }

    .brand-mark {
      display: grid;
      flex: 0 0 36px;
      width: 36px;
      height: 36px;
      place-items: center;
      color: var(--paper);
      background: var(--green-deep);
      border-radius: 7px;
      font-family: var(--mono);
      font-size: 12px;
      font-weight: 700;
      letter-spacing: 0.04em;
    }

    .brand-copy strong {
      display: block;
      font-family: var(--serif);
      font-size: 17px;
      font-weight: 600;
      line-height: 1.3;
    }

    .brand-copy span {
      display: block;
      margin-top: 3px;
      color: var(--muted);
      font-family: var(--mono);
      font-size: 10px;
      letter-spacing: 0.08em;
    }

    .toc-label {
      margin: 22px 8px 10px;
      color: var(--muted);
      font-size: 11px;
      font-weight: 700;
      letter-spacing: 0.12em;
      text-transform: uppercase;
    }

    .toc {
      display: flex;
      flex-direction: column;
      gap: 2px;
    }

    .toc-group {
      padding: 1px 0;
    }

    .toc-link {
      display: block;
      color: var(--ink-soft);
      text-decoration: none;
      border-left: 2px solid transparent;
      transition: color 160ms ease, background-color 160ms ease, border-color 160ms ease;
    }

    .toc-link:hover {
      color: var(--green);
      background: var(--green-soft);
    }

    .toc-link.is-active {
      color: var(--green-deep);
      background: var(--green-soft);
      border-left-color: var(--green);
    }

    .toc-level-2 {
      padding: 7px 10px;
      font-size: 13px;
      font-weight: 600;
      line-height: 1.55;
    }

    .toc-children {
      display: none;
      padding: 2px 0 7px 9px;
    }

    .toc-group:has(.toc-level-2.is-active) .toc-children,
    .toc-group:has(.toc-level-3.is-active) .toc-children {
      display: block;
    }

    .toc-level-3 {
      padding: 4px 8px;
      color: var(--muted);
      font-size: 12px;
      line-height: 1.55;
    }

    .sidebar-footer {
      margin-top: auto;
      padding: 24px 8px 0;
      border-top: 1px solid var(--line);
    }

    .sidebar-footer p {
      margin: 0 0 12px;
      color: var(--muted);
      font-size: 11px;
      line-height: 1.6;
    }

    .print-button,
    .nav-toggle,
    .back-to-top {
      border: 1px solid var(--line-strong);
      background: var(--paper-raised);
      color: var(--ink);
      border-radius: 6px;
      cursor: pointer;
    }

    .print-button {
      width: 100%;
      padding: 9px 12px;
      font-size: 12px;
      font-weight: 600;
    }

    .print-button:hover,
    .nav-toggle:hover,
    .back-to-top:hover {
      border-color: var(--green);
      color: var(--green);
    }

    .main {
      min-width: 0;
    }

    .article {
      width: 100%;
    }

    .hero {
      position: relative;
      overflow: hidden;
      padding: 64px clamp(24px, 5vw, 72px) 46px;
      background: var(--paper);
      border-bottom: 1px solid var(--line);
    }

    .hero-inner {
      display: grid;
      grid-template-columns: minmax(0, 1.3fr) minmax(250px, 0.7fr);
      gap: clamp(34px, 6vw, 76px);
      align-items: center;
      max-width: var(--content-width);
      margin: 0 auto;
    }

    .eyebrow {
      display: inline-flex;
      gap: 9px;
      align-items: center;
      margin-bottom: 20px;
      color: var(--green);
      font-family: var(--mono);
      font-size: 11px;
      font-weight: 700;
      letter-spacing: 0.1em;
    }

    .eyebrow::before {
      width: 24px;
      height: 2px;
      background: var(--orange);
      content: "";
    }

    .hero h1 {
      max-width: 640px;
      margin: 0;
      font-family: var(--serif);
      font-size: clamp(42px, 5vw, 68px);
      font-weight: 600;
      letter-spacing: 0;
      line-height: 1.03;
    }

    .hero h1 span {
      display: block;
      margin-top: 9px;
      color: var(--green-deep);
    }

    .hero-lead {
      max-width: 620px;
      margin: 24px 0 0;
      color: var(--ink-soft);
      font-size: 16px;
      line-height: 1.85;
    }

    .hero-stats {
      display: flex;
      flex-wrap: wrap;
      gap: 0;
      margin: 28px 0 0;
      color: var(--muted);
      font-family: var(--mono);
      font-size: 11px;
    }

    .hero-stats span {
      display: inline-flex;
      align-items: center;
    }

    .hero-stats span + span::before {
      width: 1px;
      height: 12px;
      margin: 0 13px;
      background: var(--line-strong);
      content: "";
    }

    .attention-demo {
      padding: 22px;
      background: var(--bg);
      border: 1px solid var(--line);
      border-radius: 8px;
      box-shadow: var(--shadow);
    }

    .attention-demo-head {
      display: flex;
      justify-content: space-between;
      margin-bottom: 12px;
      color: var(--muted);
      font-family: var(--mono);
      font-size: 10px;
      letter-spacing: 0.06em;
    }

    .matrix-axis {
      display: grid;
      grid-template-columns: 42px repeat(4, 1fr);
      gap: 4px;
      align-items: center;
      color: var(--muted);
      font-size: 10px;
      text-align: center;
    }

    .matrix-axis span:first-child {
      text-align: left;
    }

    .attention-matrix {
      display: grid;
      grid-template-columns: 42px repeat(4, 1fr);
      gap: 4px;
      margin-top: 4px;
    }

    .matrix-row-label {
      display: flex;
      align-items: center;
      color: var(--ink-soft);
      font-size: 11px;
      font-weight: 600;
    }

    .heat {
      display: grid;
      aspect-ratio: 1;
      place-items: center;
      min-width: 0;
      color: var(--ink);
      border-radius: 4px;
      font-family: var(--mono);
      font-size: 10px;
    }

    .heat-1 { background: color-mix(in srgb, var(--green) 8%, var(--paper)); }
    .heat-2 { background: color-mix(in srgb, var(--green) 20%, var(--paper)); }
    .heat-3 { background: color-mix(in srgb, var(--green) 38%, var(--paper)); }
    .heat-4 { background: color-mix(in srgb, var(--green) 62%, var(--paper)); color: #fff; }
    .heat-5 { background: var(--green-deep); color: #fff; }

    .demo-formula {
      margin-top: 18px;
      padding-top: 16px;
      color: var(--green-deep);
      border-top: 1px solid var(--line);
      font-family: var(--serif);
      font-size: 19px;
      font-style: italic;
      text-align: center;
    }

    .article-content {
      max-width: var(--content-width);
      margin: 0 auto;
      padding: 12px clamp(24px, 5vw, 64px) 96px;
    }

    .article-content > p {
      margin: 0 0 1.2em;
      color: var(--ink-soft);
    }

    .article-content h2 {
      position: relative;
      margin: 82px 0 30px;
      padding-top: 22px;
      border-top: 1px solid var(--line-strong);
      font-family: var(--serif);
      font-size: clamp(27px, 3vw, 36px);
      font-weight: 600;
      letter-spacing: 0;
      line-height: 1.28;
    }

    .article-content h2::before {
      position: absolute;
      top: -1px;
      left: 0;
      width: 54px;
      height: 2px;
      background: var(--orange);
      content: "";
    }

    .article-content h3 {
      margin: 46px 0 18px;
      color: var(--green-deep);
      font-family: var(--serif);
      font-size: 23px;
      font-weight: 600;
      letter-spacing: 0;
      line-height: 1.4;
    }

    .article-content h4 {
      margin: 32px 0 12px;
      font-size: 18px;
      font-weight: 700;
      line-height: 1.5;
    }

    .heading-anchor {
      position: absolute;
      margin-left: -0.7em;
      color: var(--orange);
      opacity: 0;
      text-decoration: none;
      transition: opacity 150ms ease;
    }

    h2:hover .heading-anchor,
    h3:hover .heading-anchor,
    .heading-anchor:focus {
      opacity: 1;
    }

    .article-content ul,
    .article-content ol {
      margin: 0 0 1.35em;
      padding-left: 1.45em;
      color: var(--ink-soft);
    }

    .article-content li {
      margin: 0.28em 0;
      padding-left: 0.2em;
    }

    .article-content li::marker {
      color: var(--green);
    }

    .article-content blockquote {
      position: relative;
      margin: 30px 0;
      padding: 24px 28px 24px 31px;
      color: var(--ink);
      background: var(--green-soft);
      border-left: 3px solid var(--green);
      border-radius: 0 8px 8px 0;
    }

    .article-content blockquote p {
      margin: 0;
      color: inherit;
    }

    .article-content blockquote p + p {
      margin-top: 0.6em;
    }

    .article-content hr {
      height: 1px;
      margin: 42px 0;
      background: var(--line);
      border: 0;
    }

    .article-content code {
      padding: 0.14em 0.36em;
      color: var(--green-deep);
      background: var(--green-soft);
      border: 1px solid color-mix(in srgb, var(--green) 16%, var(--line));
      border-radius: 4px;
      font-family: var(--mono);
      font-size: 0.86em;
    }

    .code-shell {
      margin: 28px 0 34px;
      overflow: hidden;
      background: var(--code-bg);
      border: 1px solid color-mix(in srgb, var(--code-bg) 80%, var(--line));
      border-radius: 8px;
      box-shadow: 0 10px 26px rgba(11, 22, 17, 0.12);
    }

    .code-toolbar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      min-height: 42px;
      padding: 7px 12px 7px 16px;
      color: #9fb2aa;
      border-bottom: 1px solid rgba(255, 255, 255, 0.09);
      font-family: var(--mono);
      font-size: 10px;
      letter-spacing: 0.08em;
      text-transform: uppercase;
    }

    .quiet-button {
      min-height: 30px;
      padding: 5px 10px;
      color: var(--muted);
      background: transparent;
      border: 1px solid var(--line);
      border-radius: 5px;
      font-family: var(--sans);
      font-size: 11px;
      font-weight: 600;
      cursor: pointer;
    }

    .quiet-button:hover {
      color: var(--green);
      border-color: var(--green);
    }

    .code-toolbar .quiet-button {
      color: #c4d3cc;
      border-color: rgba(255, 255, 255, 0.18);
    }

    .code-toolbar .quiet-button:hover {
      color: #fff;
      border-color: #fff;
    }

    .code-shell pre {
      margin: 0;
      padding: 20px 22px 22px;
      overflow: auto;
      color: var(--code-ink);
      background: transparent;
      font-family: var(--mono);
      font-size: 13px;
      line-height: 1.75;
    }

    .code-shell code {
      padding: 0;
      color: inherit;
      background: none;
      border: 0;
      font-size: inherit;
    }

    .diagram-shell {
      margin: 34px 0 42px;
      padding: 0;
      overflow: hidden;
      background: var(--paper-raised);
      border: 1px solid var(--line-strong);
      border-radius: 8px;
    }

    .diagram-toolbar {
      display: flex;
      gap: 16px;
      align-items: center;
      justify-content: space-between;
      min-height: 44px;
      padding: 7px 10px 7px 16px;
      background: color-mix(in srgb, var(--green-soft) 58%, var(--paper));
      border-bottom: 1px solid var(--line);
    }

    .diagram-kicker {
      display: inline-flex;
      gap: 8px;
      align-items: center;
      color: var(--green-deep);
      font-family: var(--mono);
      font-size: 10px;
      font-weight: 700;
      letter-spacing: 0.08em;
    }

    .status-dot {
      width: 7px;
      height: 7px;
      background: var(--orange);
      border-radius: 50%;
    }

    .diagram-actions {
      display: flex;
      gap: 6px;
    }

    .mermaid {
      margin: 0;
      padding: 28px 22px;
      overflow: auto;
      background: transparent;
      font-family: var(--sans);
      text-align: center;
    }

    .mermaid[data-processed="true"] {
      padding: 28px 18px;
    }

    .mermaid svg {
      max-width: 100%;
      height: auto;
    }

    .mermaid:not([data-processed="true"]) {
      color: var(--muted);
      font-family: var(--mono);
      font-size: 12px;
      line-height: 1.65;
      text-align: left;
      white-space: pre-wrap;
    }

    .diagram-caption {
      padding: 0 18px 14px;
      color: var(--muted);
      font-family: var(--mono);
      font-size: 10px;
      letter-spacing: 0.06em;
      text-align: right;
    }

    .diagram-source {
      border-top: 1px solid var(--line);
    }

    .diagram-source summary {
      padding: 10px 18px;
      color: var(--muted);
      font-size: 11px;
      cursor: pointer;
    }

    .diagram-source pre {
      margin: 0;
      padding: 18px;
      overflow: auto;
      color: var(--code-ink);
      background: var(--code-bg);
      font-family: var(--mono);
      font-size: 12px;
      line-height: 1.65;
    }

    .diagram-source code {
      padding: 0;
      color: inherit;
      background: none;
      border: 0;
    }

    .table-wrap {
      margin: 28px 0 34px;
      overflow-x: auto;
      border-top: 1px solid var(--line-strong);
      border-bottom: 1px solid var(--line-strong);
    }

    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 14px;
      line-height: 1.65;
    }

    th,
    td {
      padding: 12px 14px;
      text-align: left;
      vertical-align: top;
      border-bottom: 1px solid var(--line);
    }

    th {
      color: var(--green-deep);
      background: var(--green-soft);
      font-weight: 700;
    }

    tr:last-child td {
      border-bottom: 0;
    }

    mjx-container[display="true"] {
      margin: 1.5em 0 !important;
      overflow-x: auto;
      overflow-y: hidden;
    }

    .visual-card {
      margin: 32px 0 38px;
      padding: 24px;
      background: var(--paper-raised);
      border: 1px solid var(--line-strong);
      border-radius: 8px;
      box-shadow: 0 10px 28px rgba(24, 42, 34, 0.06);
    }

    .visual-title {
      margin-bottom: 18px;
      color: var(--green-deep);
      font-family: var(--mono);
      font-size: 11px;
      font-weight: 700;
      letter-spacing: 0.08em;
      text-transform: uppercase;
    }

    .flow-track {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 10px;
    }

    .flow-step {
      position: relative;
      min-width: 0;
      padding: 15px 13px 14px;
      background: var(--green-soft);
      border: 1px solid color-mix(in srgb, var(--green) 18%, var(--line));
      border-radius: 6px;
    }

    .flow-step:not(:nth-child(4n))::after {
      position: absolute;
      top: 50%;
      right: -9px;
      z-index: 2;
      color: var(--orange);
      content: "→";
      font-family: var(--mono);
      font-size: 12px;
      transform: translateY(-50%);
    }

    .flow-index {
      display: block;
      margin-bottom: 7px;
      color: var(--orange);
      font-family: var(--mono);
      font-size: 9px;
      font-weight: 700;
    }

    .flow-step strong {
      display: block;
      color: var(--ink);
      font-size: 13px;
      line-height: 1.4;
    }

    .flow-step small {
      display: block;
      margin-top: 5px;
      color: var(--muted);
      font-size: 10px;
      line-height: 1.45;
    }

    .heatmap-axis,
    .heatmap-grid {
      display: grid;
      grid-template-columns: minmax(58px, 0.7fr) repeat(3, minmax(0, 1fr));
      gap: 5px;
    }

    .heatmap-axis {
      margin-bottom: 5px;
      color: var(--muted);
      font-size: 11px;
      text-align: center;
    }

    .axis-corner {
      text-align: left;
    }

    .heatmap-row-label {
      display: grid;
      place-items: center start;
      padding-left: 6px;
      color: var(--ink-soft);
      font-size: 12px;
      font-weight: 700;
    }

    .heat-cell {
      display: grid;
      min-height: 52px;
      place-items: center;
      border-radius: 5px;
      font-family: var(--mono);
      font-size: 11px;
      font-weight: 700;
    }

    .heatmap-note {
      margin-top: 14px;
      color: var(--muted);
      font-size: 12px;
      line-height: 1.6;
    }

    .head-grid {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 12px;
    }

    .head-card {
      min-width: 0;
      padding: 18px;
      background: var(--bg);
      border: 1px solid var(--line);
      border-top: 3px solid var(--green);
      border-radius: 6px;
    }

    .head-card-b {
      border-top-color: var(--orange);
    }

    .head-card-c {
      border-top-color: #8a6f2c;
    }

    .head-number {
      color: var(--muted);
      font-family: var(--mono);
      font-size: 9px;
      letter-spacing: 0.08em;
    }

    .head-card h4 {
      margin: 8px 0 9px;
      color: var(--ink);
      font-family: var(--serif);
      font-size: 18px;
      line-height: 1.35;
    }

    .head-card p {
      margin: 0;
      color: var(--muted);
      font-size: 12px;
      line-height: 1.65;
    }

    .head-token-pair {
      display: flex;
      gap: 8px;
      align-items: center;
      justify-content: center;
      margin-top: 16px;
    }

    .head-token-pair span {
      padding: 6px 10px;
      color: var(--green-deep);
      background: var(--paper-raised);
      border: 1px solid var(--line-strong);
      border-radius: 5px;
      font-size: 12px;
      font-weight: 700;
    }

    .head-token-pair b {
      color: var(--orange);
      font-family: var(--mono);
    }

    .gqa-layout {
      display: grid;
      grid-template-columns: minmax(0, 1.35fr) 64px minmax(230px, 0.8fr);
      gap: 12px;
      align-items: center;
    }

    .gqa-queries {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 7px;
    }

    .gqa-queries span {
      padding: 10px 6px;
      color: var(--green-deep);
      background: var(--green-soft);
      border: 1px solid color-mix(in srgb, var(--green) 24%, var(--line));
      border-radius: 5px;
      font-family: var(--mono);
      font-size: 11px;
      font-weight: 700;
      text-align: center;
    }

    .gqa-links {
      display: flex;
      justify-content: space-around;
      color: var(--orange);
      font-family: var(--mono);
      font-size: 26px;
      line-height: 1;
      transform: rotate(-90deg);
    }

    .gqa-groups {
      display: grid;
      gap: 9px;
    }

    .gqa-groups > div {
      padding: 12px 14px;
      background: var(--orange-soft);
      border: 1px solid color-mix(in srgb, var(--orange) 24%, var(--line));
      border-radius: 6px;
    }

    .gqa-groups strong,
    .gqa-groups span,
    .gqa-groups small {
      display: block;
    }

    .gqa-groups strong {
      color: var(--ink);
      font-size: 12px;
    }

    .gqa-groups span {
      margin-top: 2px;
      color: var(--orange);
      font-family: var(--mono);
      font-size: 13px;
      font-weight: 700;
    }

    .gqa-groups small {
      margin-top: 3px;
      color: var(--muted);
      font-size: 10px;
    }

    .cache-layout {
      display: grid;
      grid-template-columns: minmax(0, 1fr) auto minmax(0, 1fr) auto minmax(0, 1fr);
      gap: 10px;
      align-items: stretch;
    }

    .cache-node {
      padding: 16px 14px;
      background: var(--bg);
      border: 1px solid var(--line);
      border-radius: 6px;
    }

    .cache-current {
      border-color: color-mix(in srgb, var(--orange) 50%, var(--line));
    }

    .cache-output {
      border-color: color-mix(in srgb, var(--green) 45%, var(--line));
    }

    .node-kicker,
    .cache-node strong,
    .cache-node small {
      display: block;
    }

    .node-kicker {
      color: var(--muted);
      font-family: var(--mono);
      font-size: 9px;
      font-weight: 700;
      letter-spacing: 0.07em;
    }

    .cache-node strong {
      margin-top: 9px;
      color: var(--ink);
      font-size: 12px;
      line-height: 1.5;
    }

    .cache-node small {
      margin-top: 5px;
      color: var(--muted);
      font-size: 10px;
      line-height: 1.5;
    }

    .cache-arrow {
      display: grid;
      place-items: center;
      color: var(--orange);
      font-family: var(--mono);
    }

    .summary-pipeline {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 9px;
    }

    .summary-pipeline > div {
      min-width: 0;
      padding: 15px 12px;
      background: var(--green-soft);
      border-left: 3px solid var(--green);
      border-radius: 0 5px 5px 0;
    }

    .summary-pipeline span,
    .summary-pipeline strong,
    .summary-pipeline small {
      display: block;
    }

    .summary-pipeline span {
      color: var(--orange);
      font-family: var(--mono);
      font-size: 9px;
      font-weight: 700;
    }

    .summary-pipeline strong {
      margin-top: 6px;
      color: var(--ink);
      font-size: 12px;
      line-height: 1.4;
    }

    .summary-pipeline small {
      margin-top: 4px;
      color: var(--muted);
      font-size: 10px;
      line-height: 1.4;
    }

    .quiz {
      margin: 32px 0 38px;
      padding: 26px;
      background: var(--paper-raised);
      border: 1px solid var(--line-strong);
      border-radius: 8px;
      box-shadow: var(--shadow);
    }

    .quiz-header {
      display: flex;
      gap: 20px;
      align-items: flex-end;
      justify-content: space-between;
      padding-bottom: 18px;
      border-bottom: 1px solid var(--line);
    }

    .quiz-kicker {
      color: var(--orange);
      font-family: var(--mono);
      font-size: 9px;
      font-weight: 700;
      letter-spacing: 0.1em;
    }

    .quiz-header h3 {
      margin: 5px 0 0;
      color: var(--ink);
      font-family: var(--serif);
      font-size: 24px;
    }

    .quiz-score strong {
      color: var(--green);
      font-family: var(--mono);
      font-size: 22px;
    }

    .quiz-score span {
      color: var(--muted);
      font-size: 11px;
    }

    .quiz-question {
      padding: 22px 0;
      border-bottom: 1px solid var(--line);
    }

    .quiz-question p {
      display: flex;
      gap: 10px;
      margin: 0 0 14px;
      color: var(--ink);
      font-size: 15px;
      font-weight: 700;
      line-height: 1.6;
    }

    .quiz-question p span {
      flex: 0 0 auto;
      color: var(--orange);
      font-family: var(--mono);
      font-size: 10px;
      line-height: 2.2;
    }

    .quiz-question label {
      display: flex;
      gap: 10px;
      align-items: flex-start;
      margin-top: 7px;
      padding: 10px 12px;
      color: var(--ink-soft);
      background: var(--bg);
      border: 1px solid transparent;
      border-radius: 5px;
      font-size: 13px;
      line-height: 1.55;
      cursor: pointer;
      transition: border-color 150ms ease, background-color 150ms ease;
    }

    .quiz-question label:hover {
      border-color: var(--line-strong);
    }

    .quiz-question input {
      flex: 0 0 auto;
      width: 16px;
      height: 16px;
      margin: 2px 0 0;
      accent-color: var(--green);
    }

    .quiz-question label.is-correct {
      color: var(--green-deep);
      background: var(--green-soft);
      border-color: var(--green);
    }

    .quiz-question label.is-wrong {
      color: var(--orange);
      background: var(--orange-soft);
      border-color: var(--orange);
    }

    .quiz-actions {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      align-items: center;
      padding-top: 20px;
    }

    .quiz-submit,
    .quiz-reset {
      min-height: 39px;
      padding: 8px 16px;
      border-radius: 5px;
      font-size: 12px;
      font-weight: 700;
      cursor: pointer;
    }

    .quiz-submit {
      color: #fff;
      background: var(--green);
      border: 1px solid var(--green);
    }

    .quiz-reset {
      color: var(--ink-soft);
      background: transparent;
      border: 1px solid var(--line-strong);
    }

    .quiz-submit:hover {
      background: var(--green-deep);
    }

    .quiz-reset:hover {
      color: var(--green);
      border-color: var(--green);
    }

    .quiz-actions p {
      margin: 0 0 0 auto;
      color: var(--muted);
      font-size: 12px;
      font-weight: 600;
    }

    .article-footer {
      max-width: var(--content-width);
      margin: 0 auto;
      padding: 28px clamp(24px, 5vw, 64px) 56px;
      color: var(--muted);
      border-top: 1px solid var(--line);
      font-size: 12px;
      line-height: 1.7;
    }

    .article-footer strong {
      color: var(--ink-soft);
    }

    .mobile-bar {
      display: none;
    }

    .back-to-top {
      position: fixed;
      right: 22px;
      bottom: 22px;
      z-index: 35;
      display: grid;
      width: 42px;
      height: 42px;
      place-items: center;
      color: var(--green-deep);
      font-size: 18px;
      opacity: 0;
      pointer-events: none;
      transform: translateY(8px);
      transition: opacity 160ms ease, transform 160ms ease;
    }

    .back-to-top.is-visible {
      opacity: 1;
      pointer-events: auto;
      transform: translateY(0);
    }

    .diagram-dialog {
      width: min(1180px, calc(100vw - 32px));
      max-width: none;
      max-height: calc(100vh - 32px);
      padding: 0;
      overflow: hidden;
      color: var(--ink);
      background: var(--paper);
      border: 1px solid var(--line-strong);
      border-radius: 8px;
      box-shadow: 0 28px 80px rgba(0, 0, 0, 0.28);
    }

    .diagram-dialog::backdrop {
      background: rgba(7, 14, 11, 0.66);
      backdrop-filter: blur(3px);
    }

    .dialog-toolbar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 10px 12px 10px 18px;
      color: var(--muted);
      border-bottom: 1px solid var(--line);
      font-family: var(--mono);
      font-size: 11px;
    }

    .dialog-body {
      max-height: calc(100vh - 100px);
      padding: 26px;
      overflow: auto;
      text-align: center;
    }

    .dialog-body svg {
      max-width: 100%;
      height: auto;
    }

    .is-hidden {
      display: none;
    }

    @media (max-width: 980px) {
      .shell {
        display: block;
      }

      .mobile-bar {
        position: sticky;
        top: 0;
        z-index: 60;
        display: flex;
        align-items: center;
        justify-content: space-between;
        min-height: 58px;
        padding: 8px 16px;
        background: color-mix(in srgb, var(--paper) 94%, transparent);
        border-bottom: 1px solid var(--line);
        backdrop-filter: blur(12px);
      }

      .mobile-title {
        font-family: var(--serif);
        font-size: 16px;
        font-weight: 600;
      }

      .nav-toggle {
        min-height: 38px;
        padding: 7px 12px;
        font-size: 12px;
        font-weight: 600;
      }

      .sidebar {
        position: fixed;
        inset: 0 auto 0 0;
        z-index: 100;
        width: min(86vw, 330px);
        height: 100vh;
        box-shadow: 18px 0 50px rgba(0, 0, 0, 0.2);
        transform: translateX(-105%);
        transition: transform 220ms ease;
      }

      .sidebar.is-open {
        transform: translateX(0);
      }

      .sidebar-scrim {
        position: fixed;
        inset: 0;
        z-index: 90;
        display: none;
        background: rgba(5, 12, 9, 0.5);
      }

      .sidebar-scrim.is-open {
        display: block;
      }
    }

    @media (max-width: 760px) {
      body {
        font-size: 16px;
      }

      .hero {
        padding: 42px 22px 34px;
      }

      .hero-inner {
        grid-template-columns: 1fr;
        gap: 34px;
      }

      .hero h1 {
        font-size: clamp(40px, 12vw, 56px);
      }

      .hero-lead {
        font-size: 15px;
      }

      .attention-demo {
        max-width: 360px;
      }

      .article-content {
        padding: 4px 22px 70px;
      }

      .article-content h2 {
        margin-top: 62px;
      }

      .article-content h2::before {
        width: 38px;
      }

      .article-content h3 {
        font-size: 21px;
      }

      .diagram-toolbar {
        align-items: flex-start;
      }

      .diagram-actions {
        flex-wrap: wrap;
        justify-content: flex-end;
      }

      .quiet-button {
        min-height: 36px;
      }

      .mermaid[data-processed="true"] {
        padding: 20px 10px;
        text-align: left;
      }

      .visual-card,
      .quiz {
        padding: 18px;
      }

      .flow-track,
      .summary-pipeline {
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }

      .flow-step::after {
        display: none;
      }

      .head-grid {
        grid-template-columns: 1fr;
      }

      .gqa-layout,
      .cache-layout {
        grid-template-columns: 1fr;
      }

      .gqa-links,
      .cache-arrow {
        transform: rotate(90deg);
      }

      .gqa-links {
        justify-content: center;
        gap: 14px;
      }

      .cache-arrow {
        min-height: 24px;
      }

      .quiz-header {
        align-items: flex-start;
      }

      .quiz-actions p {
        width: 100%;
        margin-left: 0;
      }

      .article-footer {
        padding-inline: 22px;
      }

      .back-to-top {
        right: 14px;
        bottom: 14px;
      }
    }

    @media (prefers-reduced-motion: reduce) {
      html {
        scroll-behavior: auto;
      }

      *,
      *::before,
      *::after {
        transition-duration: 0.01ms !important;
      }
    }

    @media (prefers-color-scheme: dark) {
      :root {
        --bg: #111815;
        --paper: #161f1b;
        --paper-raised: #1a2420;
        --ink: #e9efeb;
        --ink-soft: #c0ccc5;
        --muted: #93a39b;
        --line: #2a3731;
        --line-strong: #3b4a43;
        --green: #79c5aa;
        --green-soft: #1b3029;
        --green-deep: #9ed8c3;
        --orange: #e4936c;
        --orange-soft: #38251d;
        --code-bg: #0c1310;
        --code-ink: #dbe8e1;
        --shadow: 0 16px 44px rgba(0, 0, 0, 0.24);
      }

      .brand-mark {
        color: #102019;
      }

      .heat-4,
      .heat-5 {
        color: #102019;
      }

      .mobile-bar {
        background: color-mix(in srgb, var(--paper) 92%, transparent);
      }
    }

    @media print {
      @page {
        margin: 16mm 15mm;
      }

      :root {
        --bg: #fff;
        --paper: #fff;
        --paper-raised: #fff;
        --ink: #111;
        --ink-soft: #222;
        --muted: #555;
        --line: #ccc;
        --line-strong: #aaa;
      }

      body {
        background: #fff;
        color: #111;
        font-size: 11pt;
        line-height: 1.7;
      }

      .reading-progress,
      .sidebar,
      .mobile-bar,
      .back-to-top,
      .diagram-actions,
      .diagram-source,
      .code-toolbar,
      .diagram-dialog,
      .sidebar-scrim {
        display: none !important;
      }

      .shell {
        display: block;
        max-width: none;
      }

      .hero {
        padding: 0 0 22pt;
        border-bottom: 1px solid #999;
      }

      .hero-inner {
        display: block;
        max-width: none;
      }

      .hero h1 {
        font-size: 34pt;
      }

      .attention-demo {
        display: none;
      }

      .article-content {
        max-width: none;
        padding: 0;
      }

      .article-content h2 {
        margin-top: 28pt;
        break-after: avoid;
        font-size: 19pt;
      }

      .article-content h3 {
        break-after: avoid;
        font-size: 14pt;
      }

      .diagram-shell,
      .code-shell,
      .visual-card,
      .quiz,
      blockquote,
      table,
      mjx-container[display="true"] {
        break-inside: avoid;
      }

      .diagram-shell {
        box-shadow: none;
      }

      .mermaid[data-processed="true"] {
        padding: 12pt;
      }

      .mermaid svg {
        max-height: 210mm;
      }

      .code-shell pre,
      .diagram-source pre {
        color: #111;
        background: #f5f5f5;
      }

      .article-footer {
        max-width: none;
        padding-inline: 0;
      }
    }
  </style>
</head>
<body>
  <div class="reading-progress" aria-hidden="true"><span id="readingProgress"></span></div>

  <div class="sidebar-scrim" id="sidebarScrim"></div>

  <div class="shell">
    <aside class="sidebar" id="sidebar" aria-label="文档目录">
      <div class="brand">
        <div class="brand-mark">AT</div>
        <div class="brand-copy">
          <strong>Attention 计算详解</strong>
          <span>STEP-BY-STEP NOTES</span>
        </div>
      </div>

      <div class="toc-label">文档目录</div>
      <nav class="toc" id="toc">
        ${tocHtml}
      </nav>

      <div class="sidebar-footer">
        <p>14 个章节，覆盖标准 Attention、PyTorch 实现与现代 LLM 优化。</p>
        <button class="print-button" type="button" id="printButton">打印 / 保存 PDF</button>
      </div>
    </aside>

    <main class="main">
      <div class="mobile-bar">
        <span class="mobile-title">Attention 完整计算过程</span>
        <button class="nav-toggle" type="button" id="navToggle" aria-controls="sidebar" aria-expanded="false">目录</button>
      </div>

      <article class="article">
        <header class="hero">
          <div class="hero-inner">
            <div>
              <div class="eyebrow">TRANSFORMER / ATTENTION</div>
              <h1>Attention<span>完整计算过程</span></h1>
              <p class="hero-lead">
                从 Token Embedding 和 Q、K、V 投影开始，沿着矩阵计算、Softmax、
                Multi-Head、Mask 与 KV Cache 的完整数据流，理解 Transformer 注意力机制。
              </p>
              <div class="hero-stats">
                <span>14 个章节</span>
                <span>69 组公式</span>
                <span>约 30 分钟</span>
              </div>
            </div>

            <aside class="attention-demo" aria-label="注意力权重矩阵示意">
              <div class="attention-demo-head">
                <span>ATTENTION MAP</span>
                <span>3 × 3</span>
              </div>
              <div class="heatmap-axis" aria-hidden="true">
                <span class="axis-corner">Q / K</span>
                <span>我</span><span>喜欢</span><span>苹果</span>
              </div>
              <div class="heatmap-grid" aria-label="我、喜欢、苹果三个 Token 的注意力权重示意">
                <span class="heatmap-row-label">我</span>
                <span class="heat-cell heat-4">42.23%</span><span class="heat-cell heat-2">15.54%</span><span class="heat-cell heat-4">42.23%</span>
                <span class="heatmap-row-label">喜欢</span>
                <span class="heat-cell heat-1">1.59%</span><span class="heat-cell heat-5">86.68%</span><span class="heat-cell heat-2">11.73%</span>
                <span class="heatmap-row-label">苹果</span>
                <span class="heat-cell heat-2">15.54%</span><span class="heat-cell heat-4">42.23%</span><span class="heat-cell heat-4">42.23%</span>
              </div>
              <div class="demo-formula">softmax(QKᵀ / √dₖ)V</div>
            </aside>
          </div>
        </header>

        <div class="article-content" id="articleContent">
          ${bodyHtml}
        </div>

        <footer class="article-footer">
          <strong>Transformer Attention 完整计算过程详解</strong><br>
          整理于 2026-11-18。涵盖数学推导、数字案例、PyTorch 实现、RoPE、GQA 与 KV Cache。
        </footer>
      </article>
    </main>
  </div>

  <button class="back-to-top" type="button" id="backToTop" aria-label="回到页面顶部">↑</button>

  <dialog class="diagram-dialog" id="diagramDialog">
    <div class="dialog-toolbar">
      <span id="dialogTitle">结构图</span>
      <button class="quiet-button" type="button" id="closeDialog">关闭</button>
    </div>
    <div class="dialog-body" id="dialogBody"></div>
  </dialog>

  <script>
    window.MathJax = {
      tex: {
        inlineMath: [["\\\\(", "\\\\)"]],
        displayMath: [["\\\\[", "\\\\]"]],
        processEscapes: true
      },
      options: {
        skipHtmlTags: ["script", "noscript", "style", "textarea", "pre", "code"]
      }
    };
  </script>
  <script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.min.js"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/@highlightjs/cdn-assets@11.11.1/highlight.min.js"></script>
  <script>
    (() => {
      const sidebar = document.getElementById("sidebar");
      const scrim = document.getElementById("sidebarScrim");
      const navToggle = document.getElementById("navToggle");
      const progress = document.getElementById("readingProgress");
      const backToTop = document.getElementById("backToTop");
      const printButton = document.getElementById("printButton");
      const dialog = document.getElementById("diagramDialog");
      const dialogBody = document.getElementById("dialogBody");
      const dialogTitle = document.getElementById("dialogTitle");
      const closeDialog = document.getElementById("closeDialog");
      const tocLinks = [...document.querySelectorAll(".toc-link")];
      const sections = [...document.querySelectorAll(".article-content h2[id], .article-content h3[id]")];
      let activeId = "";
      let ticking = false;

      const closeSidebar = () => {
        sidebar.classList.remove("is-open");
        scrim.classList.remove("is-open");
        navToggle.setAttribute("aria-expanded", "false");
        document.body.style.overflow = "";
      };

      navToggle.addEventListener("click", () => {
        const isOpen = !sidebar.classList.contains("is-open");
        sidebar.classList.toggle("is-open", isOpen);
        scrim.classList.toggle("is-open", isOpen);
        navToggle.setAttribute("aria-expanded", String(isOpen));
        document.body.style.overflow = isOpen ? "hidden" : "";
      });

      scrim.addEventListener("click", closeSidebar);

      tocLinks.forEach((link) => {
        link.addEventListener("click", () => {
          if (window.matchMedia("(max-width: 980px)").matches) closeSidebar();
        });
      });

      const setActiveLink = () => {
        const offset = 150;
        let current = sections[0];

        for (const section of sections) {
          if (section.getBoundingClientRect().top <= offset) current = section;
          else break;
        }

        if (!current || current.id === activeId) return;
        activeId = current.id;

        tocLinks.forEach((link) => {
          const isActive = link.getAttribute("href") === "#" + activeId;
          link.classList.toggle("is-active", isActive);
          if (isActive) link.setAttribute("aria-current", "location");
          else link.removeAttribute("aria-current");
        });
      };

      const updateScrollState = () => {
        const scrollTop = window.scrollY;
        const docHeight = document.documentElement.scrollHeight - window.innerHeight;
        progress.style.width = (docHeight > 0 ? Math.min(100, (scrollTop / docHeight) * 100) : 0) + "%";
        backToTop.classList.toggle("is-visible", scrollTop > 700);
        setActiveLink();
        ticking = false;
      };

      window.addEventListener("scroll", () => {
        if (!ticking) {
          requestAnimationFrame(updateScrollState);
          ticking = true;
        }
      }, { passive: true });

      window.addEventListener("resize", updateScrollState);
      updateScrollState();

      backToTop.addEventListener("click", () => {
        window.scrollTo({ top: 0, behavior: "smooth" });
      });

      printButton.addEventListener("click", () => window.print());

      const quiz = document.querySelector("[data-quiz]");
      if (quiz) {
        const questions = [...quiz.querySelectorAll(".quiz-question")];
        const countLabel = quiz.querySelector("[data-quiz-count]");
        const resultLabel = quiz.querySelector("[data-quiz-result]");
        const submitButton = quiz.querySelector("[data-quiz-submit]");
        const resetButton = quiz.querySelector("[data-quiz-reset]");

        const updateQuizCount = () => {
          const answered = questions.filter(
            (question) => question.querySelector("input:checked"),
          ).length;
          countLabel.textContent = String(answered);
          return answered;
        };

        quiz.querySelectorAll("input").forEach((input) => {
          input.addEventListener("change", updateQuizCount);
        });

        submitButton.addEventListener("click", () => {
          const answered = updateQuizCount();
          if (answered < questions.length) {
            resultLabel.textContent =
              "还有 " + (questions.length - answered) + " 题未作答";
            return;
          }

          let score = 0;
          questions.forEach((question) => {
            const correctAnswer = question.dataset.correct;
            const selected = question.querySelector("input:checked");
            question.querySelectorAll("label").forEach((label) => {
              label.classList.remove("is-correct", "is-wrong");
            });

            const selectedLabel = selected.closest("label");
            if (selected.value === correctAnswer) {
              selectedLabel.classList.add("is-correct");
              score += 1;
            } else {
              selectedLabel.classList.add("is-wrong");
              const correctInput = question.querySelector(
                'input[value="' + correctAnswer + '"]',
              );
              correctInput.closest("label").classList.add("is-correct");
            }
          });

          resultLabel.textContent =
            score === questions.length
              ? "全部正确，已经掌握核心计算链。"
              : "答对 " +
                score +
                "/" +
                questions.length +
                " 题，绿色为正确答案。";
        });

        resetButton.addEventListener("click", () => {
          quiz.querySelectorAll("input").forEach((input) => {
            input.checked = false;
          });
          quiz.querySelectorAll("label").forEach((label) => {
            label.classList.remove("is-correct", "is-wrong");
          });
          resultLabel.textContent = "";
          updateQuizCount();
        });
      }

      const copyText = async (text, button) => {
        try {
          await navigator.clipboard.writeText(text);
        } catch {
          const textarea = document.createElement("textarea");
          textarea.value = text;
          textarea.setAttribute("readonly", "");
          textarea.style.position = "fixed";
          textarea.style.opacity = "0";
          document.body.appendChild(textarea);
          textarea.select();
          document.execCommand("copy");
          textarea.remove();
        }

        const original = button.textContent;
        button.textContent = "已复制";
        window.setTimeout(() => {
          button.textContent = original;
        }, 1400);
      };

      document.querySelectorAll("[data-copy-code]").forEach((button) => {
        button.addEventListener("click", () => {
          const code = button.closest(".code-shell").querySelector("code").textContent;
          copyText(code, button);
        });
      });

      document.querySelectorAll("[data-copy-diagram]").forEach((button) => {
        button.addEventListener("click", () => {
          const code = button.closest(".diagram-shell").querySelector(".mermaid").textContent;
          copyText(code, button);
        });
      });

      const closeModal = () => {
        dialogBody.innerHTML = "";
        if (dialog.open) dialog.close();
      };

      closeDialog.addEventListener("click", closeModal);
      dialog.addEventListener("click", (event) => {
        if (event.target === dialog) closeModal();
      });

      document.querySelectorAll("[data-zoom-diagram]").forEach((button) => {
        button.addEventListener("click", () => {
          const figure = button.closest(".diagram-shell");
          const svg = figure.querySelector(".mermaid svg");
          if (!svg) return;
          dialogTitle.textContent = figure.querySelector(".diagram-caption").textContent;
          dialogBody.innerHTML = svg.outerHTML;
          dialog.showModal();
        });
      });

      const waitFor = (getter, timeout = 5000) =>
        new Promise((resolve) => {
          const started = Date.now();
          const check = () => {
            const value = getter();
            if (value || Date.now() - started > timeout) resolve(value);
            else window.setTimeout(check, 80);
          };
          check();
        });

      window.addEventListener("DOMContentLoaded", async () => {
        const figures = [...document.querySelectorAll("[data-diagram]")];
        figures.forEach((figure, index) => {
          const number = String(index + 1).padStart(2, "0");
          figure.querySelector(".diagram-caption").textContent = "结构图 " + number;
        });

        const mermaidApi = await waitFor(() => window.mermaid, 6000);
        if (mermaidApi) {
          const dark = window.matchMedia("(prefers-color-scheme: dark)").matches;
          mermaidApi.initialize({
            startOnLoad: false,
            securityLevel: "loose",
            theme: "base",
            fontFamily: '"PingFang SC", "Microsoft YaHei", sans-serif',
            themeVariables: dark
              ? {
                  background: "#1a2420",
                  primaryColor: "#244239",
                  primaryTextColor: "#edf4f0",
                  primaryBorderColor: "#6fb69d",
                  secondaryColor: "#35291f",
                  secondaryTextColor: "#f1e7df",
                  secondaryBorderColor: "#d18b67",
                  tertiaryColor: "#202d28",
                  tertiaryTextColor: "#dfe8e3",
                  lineColor: "#8fa69c",
                  textColor: "#e7efeb",
                  clusterBkg: "#18211d",
                  clusterBorder: "#43544c",
                  edgeLabelBackground: "#1a2420"
                }
              : {
                  background: "#ffffff",
                  primaryColor: "#e7f0eb",
                  primaryTextColor: "#17201c",
                  primaryBorderColor: "#3c806c",
                  secondaryColor: "#f7e9e1",
                  secondaryTextColor: "#17201c",
                  secondaryBorderColor: "#bd603b",
                  tertiaryColor: "#f7faf8",
                  tertiaryTextColor: "#17201c",
                  lineColor: "#6f857b",
                  textColor: "#17201c",
                  clusterBkg: "#fbfcfa",
                  clusterBorder: "#c9d3cd",
                  edgeLabelBackground: "#ffffff"
                },
            flowchart: {
              htmlLabels: true,
              useMaxWidth: true,
              curve: "basis",
              padding: 14
            }
          });

          for (const node of document.querySelectorAll(".mermaid")) {
            try {
              await mermaidApi.run({ nodes: [node] });
            } catch (error) {
              node.classList.add("mermaid-error");
              console.error("Mermaid render failed:", error);
            }
          }
        }

        const hljs = await waitFor(() => window.hljs, 4000);
        if (hljs) {
          document.querySelectorAll("pre code").forEach((block) => {
            if (!block.classList.contains("language-mermaid")) hljs.highlightElement(block);
          });
        }
      });
    })();
  </script>
</body>
</html>
`;

await fs.writeFile(outputPath, html, "utf8");
console.log(outputPath);
