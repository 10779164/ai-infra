import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const scriptsDir = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(scriptsDir, "..");
const mdPath = path.join(rootDir, "docs", "AI大模型全生命周期技术名词全解.md");
const outDir = path.join(rootDir, "file", "glossary");
const outPath = path.join(outDir, "index.html");

const CHAPTER_LINKS = {
  "00": "../00-transformer/index.html",
  "01": "../01-foundation/index.html",
  "02": "../02-data/index.html",
  "03": "../03-representation/index.html",
  "04": "../04-architecture/index.html",
  "05": "../05-pretraining/index.html",
  "06": "../06-sft/index.html",
  "07": "../07-alignment/index.html",
  "08": "../08-inference-app/index.html",
  "09": "../09-evaluation/index.html",
  "10": "../10-optimization/index.html",
  "11": "../11-deployment/index.html",
  "12": "../12-frontier/index.html",
};

const esc = (s) =>
  s
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");

function renderInline(text) {
  let s = esc(text.trim());
  s = s.replace(/`([^`]+)`/g, "<code>$1</code>");
  s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  return s;
}

function splitTableRow(line) {
  return line
    .trim()
    .replace(/^\|/, "")
    .replace(/\|$/, "")
    .split("|")
    .map((c) => c.trim());
}

const md = await fs.readFile(mdPath, "utf8");
const lines = md.split(/\r?\n/);

const sections = [];
let current = null;
let currentSub = null;

for (let i = 0; i < lines.length; i++) {
  const line = lines[i];
  const h2 = line.match(/^## (\d{2})\s+(.+)$/);
  if (h2) {
    current = {
      code: h2[1],
      title: h2[2].trim(),
      id: `sec-${h2[1]}`,
      summary: "",
      blocks: [],
    };
    sections.push(current);
    currentSub = null;
    continue;
  }
  if (!current) continue;

  if (line.startsWith("> ")) {
    current.summary += (current.summary ? " " : "") + line.slice(2).trim();
    continue;
  }

  const h3 = line.match(/^### (.+)$/);
  if (h3) {
    currentSub = { title: h3[1].trim(), tables: [] };
    current.blocks.push(currentSub);
    continue;
  }

  if (line.trim().startsWith("|") && i + 1 < lines.length && /^\|[\s\-:|]+\|$/.test(lines[i + 1].trim())) {
    if (!currentSub) {
      currentSub = { title: "", tables: [] };
      current.blocks.push(currentSub);
    }
    const headers = splitTableRow(line);
    i += 2; // skip separator
    const rows = [];
    while (i < lines.length && lines[i].trim().startsWith("|")) {
      rows.push(splitTableRow(lines[i]));
      i++;
    }
    i--; // adjust for outer loop
    currentSub.tables.push({ headers, rows });
  }
}

const totalRows = sections.reduce(
  (sum, s) =>
    sum +
    s.blocks.reduce(
      (bs, b) => bs + b.tables.reduce((ts, t) => ts + t.rows.length, 0),
      0
    ),
  0
);

const tocHtml = sections
  .map(
    (s, idx) => `
          <div class="toc-group">
            <a class="toc-link ${idx === 0 ? "active" : ""}" href="#${s.id}">
              <span class="toc-num">${s.code}</span>
              <span>${esc(s.title)}</span>
            </a>
          </div>`
  )
  .join("");

const sectionsHtml = sections
  .map((s) => {
    const chLink = CHAPTER_LINKS[s.code];
    const blocksHtml = s.blocks
      .map((b) => {
        const heading = b.title ? `<h3>${renderInline(b.title)}</h3>` : "";
        const tablesHtml = b.tables
          .map(
            (t) => `
            <div class="table-wrap">
              <table>
                <thead><tr>${t.headers.map((h) => `<th>${renderInline(h)}</th>`).join("")}</tr></thead>
                <tbody>
                  ${t.rows
                    .map(
                      (r) =>
                        `<tr class="glossary-row">${r
                          .map((c) => `<td>${renderInline(c)}</td>`)
                          .join("")}</tr>`
                    )
                    .join("\n                  ")}
                </tbody>
              </table>
            </div>`
          )
          .join("");
        return `<div class="topic-block">${heading}${tablesHtml}</div>`;
      })
      .join("");

    return `
          <section class="chapter-section glossary-section" id="${s.id}">
            <div class="section-header" style="display:flex;justify-content:space-between;align-items:flex-start;gap:12px;flex-wrap:wrap;">
              <div>
                <div class="section-kicker">Branch ${s.code}</div>
                <h2>${s.code} · ${esc(s.title)}</h2>
                <p class="section-desc">${renderInline(s.summary)}</p>
              </div>
              ${
                chLink
                  ? `<a class="btn-ghost" href="${chLink}" style="white-space:nowrap;">阅读详细章节 →</a>`
                  : ""
              }
            </div>
            ${blocksHtml}
          </section>`;
  })
  .join("\n");

const html = `<!doctype html>
<html lang="zh-CN">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <meta name="description" content="AI 大模型全生命周期技术名词全解（通俗对照版）：覆盖 00–12 全部 13 个分支、132 个主题组的核心术语解释与横向对比，支持实时搜索。" />
    <title>AI 大模型技术名词全解（通俗词典） | AI 大模型与 Infra 手册</title>
    <link rel="stylesheet" href="../../static/handbook.css" />
    <style>
      .glossary-search-bar {
        display: flex;
        gap: 10px;
        align-items: center;
        flex-wrap: wrap;
        margin-top: 18px;
        padding: 12px 14px;
        border-radius: var(--radius);
        background: var(--surface-soft);
        border: 1px solid var(--line);
      }
      .glossary-search-bar input {
        flex: 1;
        min-width: 220px;
        padding: 9px 14px;
        border-radius: var(--radius-sm);
        border: 1px solid var(--line-strong);
        background: var(--surface);
        font-size: 14.5px;
      }
      .glossary-search-bar input:focus {
        border-color: var(--accent);
        outline: none;
      }
      .search-status {
        font-size: 13px;
        color: var(--muted);
        white-space: nowrap;
      }
      .glossary-row.is-hidden {
        display: none;
      }
      .glossary-section.is-empty {
        display: none;
      }
    </style>
  </head>
  <body>
    <div class="reading-progress" aria-hidden="true"><div class="reading-progress-bar" id="reading-progress-bar"></div></div>

    <div class="mobile-bar">
      <button class="btn-ghost" id="mobile-menu-btn" type="button">☰ 目录</button>
      <strong>AI 技术名词全解</strong>
      <a class="btn-ghost" href="../index.html">总目录</a>
    </div>

    <div class="sidebar-backdrop" id="sidebar-backdrop"></div>

    <div class="doc-shell">
      <aside class="sidebar" id="sidebar" aria-label="分支目录">
        <div class="sidebar-head">
          <span class="chapter-badge">GLOSSARY · 00–12</span>
          <h2 class="sidebar-title">技术名词全解</h2>
          <p class="sidebar-sub">通俗解释 · 横向对比 · 实时词典检索</p>
        </div>
        <div class="sidebar-search">
          <input id="toc-filter" type="search" placeholder="筛选左侧分支..." aria-label="筛选左侧分支" />
        </div>
        <nav class="toc-nav">${tocHtml}
        </nav>
        <div class="sidebar-foot">
          <a class="btn-ghost" href="../index.html">← 总目录</a>
          <a class="btn-ghost" href="../../llm-lifecycle-mindmap.html">知识图谱</a>
          <button class="btn-ghost" id="theme-toggle" type="button">☾ 深色模式</button>
        </div>
      </aside>

      <main class="main-wrap">
        <article class="doc-article">
          <header class="hero-card">
            <div class="hero-meta">
              <span class="pill pill-accent">技术词典 · Glossary</span>
              <span class="pill">13 个分支 · ${totalRows} 条精编词条/对比</span>
              <span class="pill">同步自 Markdown 源文档</span>
            </div>
            <h1>AI 大模型全生命周期技术名词全解</h1>
            <p class="hero-lead">
              基于 <code>AI大模型全生命周期知识图谱</code> 提炼整理：先用大白话讲清每个术语在干什么，再通过横向对比表厘清易混概念（如 MHA/GQA/MLA、PPO/DPO/GRPO、DDP/ZeRO/TP/PP、GPTQ/AWQ/FP8、vLLM/SGLang 等）。支持下方实时关键词检索。
            </p>
            <div class="glossary-search-bar">
              <input id="glossary-query" type="search" placeholder="输入关键词实时搜索（如：RoPE、GRPO、PagedAttention、LoRA、NCCL、AWQ）..." aria-label="搜索技术名词" />
              <span class="search-status" id="glossary-status">共 ${totalRows} 条词条</span>
              <button class="btn-ghost" id="glossary-clear" type="button">清空</button>
            </div>
          </header>

          ${sectionsHtml}

          <footer class="chapter-footer">
            <div>
              <strong>AI 大模型技术名词全解</strong>
              <div style="font-size:13px;color:var(--muted);">配套 Markdown 源文件：docs/AI大模型全生命周期技术名词全解.md</div>
            </div>
            <div style="display:flex;gap:10px;flex-wrap:wrap;">
              <a class="btn-ghost" href="../index.html">← 返回章节总目录</a>
              <a class="btn-primary" href="../../llm-lifecycle-mindmap.html">打开交互式知识图谱</a>
            </div>
          </footer>
        </article>
      </main>
    </div>

    <script src="../../static/handbook.js"></script>
    <script>
      (() => {
        const input = document.getElementById("glossary-query");
        const status = document.getElementById("glossary-status");
        const clearBtn = document.getElementById("glossary-clear");
        const rows = Array.from(document.querySelectorAll(".glossary-row"));
        const sections = Array.from(document.querySelectorAll(".glossary-section"));
        const total = rows.length;

        function filter() {
          const q = input.value.trim().toLowerCase();
          let matched = 0;
          rows.forEach((row) => {
            const hit = !q || row.textContent.toLowerCase().includes(q);
            row.classList.toggle("is-hidden", !hit);
            if (hit) matched++;
          });
          sections.forEach((sec) => {
            const visibleRows = sec.querySelectorAll(".glossary-row:not(.is-hidden)").length;
            sec.classList.toggle("is-empty", Boolean(q) && visibleRows === 0);
          });
          status.textContent = q ? "匹配 " + matched + " / " + total + " 条" : "共 " + total + " 条词条";
        }

        input.addEventListener("input", filter);
        clearBtn.addEventListener("click", () => {
          input.value = "";
          filter();
          input.focus();
        });
      })();
    </script>
  </body>
</html>
`;

await fs.mkdir(outDir, { recursive: true });
await fs.writeFile(outPath, html, "utf8");
console.log(JSON.stringify({ output: outPath, sections: sections.length, rows: totalRows, bytes: Buffer.byteLength(html) }, null, 2));
