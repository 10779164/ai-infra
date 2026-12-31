import fs from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";

const playwrightPath =
  "C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1112-737-0_26.1112.737.0_x64__3k8sg7r9htsxt/dependencies/node/node_modules/playwright/index.mjs";
const { chromium } = await import(pathToFileURL(playwrightPath).href);

const workspace = "D:/gx/AI/AI-infra";
const htmlPath = path.join(workspace, "llm-lifecycle-mindmap.html");
const browser = await chromium.launch({ headless: true, channel: "msedge" });
const report = [];

async function assertPage(condition, message) {
  if (!condition) throw new Error(message);
}

async function getMetrics(page) {
  return page.evaluate(() => {
    const debug = window.__mindMapDebug;
    const root = document.documentElement;
    const viewport = document.querySelector("#map-viewport");
    const boxes = Array.from(document.querySelectorAll(".branch-node")).map(
      (node) => {
        const rect = node.getBoundingClientRect();
        return {
          left: rect.left,
          top: rect.top,
          right: rect.right,
          bottom: rect.bottom,
          width: rect.width,
          height: rect.height,
        };
      },
    );
    const mobileBoxes = Array.from(
      document.querySelectorAll(".mobile-branch"),
    ).map((node) => {
      const rect = node.getBoundingClientRect();
      return {
        left: rect.left,
        top: rect.top,
        right: rect.right,
        bottom: rect.bottom,
      };
    });
    const overlapCount = (items) => {
      let overlaps = 0;
      for (let index = 0; index < items.length; index += 1) {
        for (let other = index + 1; other < items.length; other += 1) {
          const a = items[index];
          const b = items[other];
          if (
            a.left < b.right - 1 &&
            a.right > b.left + 1 &&
            a.top < b.bottom - 1 &&
            a.bottom > b.top + 1
          ) {
            overlaps += 1;
          }
        }
      }
      return overlaps;
    };
    const viewportRect = viewport?.getBoundingClientRect();
    return {
      title: document.title,
      branchNodes: document.querySelectorAll(".branch-node").length,
      mobileBranchNodes: document.querySelectorAll(".mobile-branch").length,
      overviewBranches: document.querySelectorAll(".overview-branch").length,
      totals: debug?.totals,
      selectedBranch: debug?.state.selectedBranch,
      zoom: debug?.state.zoom,
      placeholdersLeft: /__[A-Z_]+__/.test(document.body.innerText),
      scrollWidth: root.scrollWidth,
      clientWidth: root.clientWidth,
      bodyHeight: document.body.scrollHeight,
      desktopMapDisplay: getComputedStyle(
        document.querySelector(".map-viewport"),
      ).display,
      mobileMapDisplay: getComputedStyle(
        document.querySelector(".mobile-map"),
      ).display,
      mapNodeOverlapCount: overlapCount(boxes),
      mobileNodeOverlapCount: overlapCount(mobileBoxes),
      mapNodesInsideViewport:
        viewportRect && boxes.length
          ? boxes.every(
              (box) =>
                box.left >= viewportRect.left - 2 &&
                box.right <= viewportRect.right + 2 &&
                box.top >= viewportRect.top - 2 &&
                box.bottom <= viewportRect.bottom + 2,
            )
          : null,
    };
  });
}

{
  const context = await browser.newContext({
    viewport: { width: 1440, height: 1000 },
    deviceScaleFactor: 1,
    acceptDownloads: true,
  });
  const page = await context.newPage();
  const errors = [];
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("console", (message) => {
    if (message.type() === "error") errors.push(message.text());
  });

  await page.goto(pathToFileURL(htmlPath).href, { waitUntil: "load" });
  await page.waitForTimeout(500);
  const initial = await getMetrics(page);
  await assertPage(initial.branchNodes === 13, "Desktop map must contain 13 branches");
  await assertPage(initial.totals.branches === 13, "Unexpected branch total");
  await assertPage(initial.totals.groups === 132, "Unexpected group total");
  await assertPage(initial.totals.items === 1100, "Unexpected item total");
  await assertPage(!initial.placeholdersLeft, "Unresolved template placeholders");
  await assertPage(
    initial.scrollWidth <= initial.clientWidth,
    "Desktop page has horizontal overflow",
  );
  await assertPage(
    initial.mapNodeOverlapCount === 0,
    "Desktop map nodes overlap",
  );
  await assertPage(
    initial.mapNodesInsideViewport,
    "Desktop map nodes are outside the map viewport",
  );

  await page.screenshot({
    path: path.join(workspace, "llm-mindmap-desktop.png"),
    fullPage: false,
  });

  await page.locator('[data-branch-id="data"]').click();
  await page.waitForTimeout(250);
  const selected = await page.evaluate(() => ({
    selectedBranch: window.__mindMapDebug.state.selectedBranch,
    title: document.querySelector(".detail-hero h2")?.textContent.trim(),
    groups: document.querySelectorAll(".group-card").length,
    openGroups: document.querySelectorAll(".group-body:not([hidden])").length,
  }));
  await assertPage(selected.selectedBranch === "data", "Data branch did not select");
  await assertPage(selected.title === "数据工程与治理", "Data detail title mismatch");
  await assertPage(selected.groups === 12, "Data branch group count mismatch");
  await assertPage(selected.openGroups === 1, "Default group should be open");

  await page.locator("#expand-all-groups").click();
  const expanded = await page.evaluate(() => ({
    openGroups: document.querySelectorAll(".group-body:not([hidden])").length,
    items: document.querySelectorAll(".tech-item").length,
  }));
  await assertPage(expanded.openGroups === 12, "Expand all did not open 12 groups");
  await assertPage(expanded.items === 100, "Data branch item count mismatch");

  await page.locator("#collapse-all-groups").click();
  const collapsed = await page.locator(".group-body:not([hidden])").count();
  await assertPage(collapsed === 0, "Collapse all left groups open");

  await page.locator("#search-input").fill("DPO");
  await page.waitForTimeout(150);
  const search = await page.evaluate(() => ({
    resultCount: document.querySelectorAll(".search-result").length,
    summary: document.querySelector(".search-summary")?.textContent.trim(),
  }));
  await assertPage(search.resultCount > 0, "Search returned no results for DPO");
  await page.locator(".search-result").first().click();
  await page.waitForTimeout(300);
  const searched = await page.evaluate(() => ({
    selectedBranch: window.__mindMapDebug.state.selectedBranch,
    title: document.querySelector(".detail-hero h2")?.textContent.trim(),
    target: document.querySelector(".tech-item.is-target")?.textContent.trim(),
  }));
  await assertPage(
    searched.selectedBranch === "alignment",
    "Search result did not open alignment branch",
  );
  await assertPage(
    searched.title === "对齐、偏好与强化学习",
    "Search result detail title mismatch",
  );
  await assertPage(Boolean(searched.target), "Search target item was not highlighted");

  const zoomBefore = await page.evaluate(() => window.__mindMapDebug.state.zoom);
  await page.locator("#zoom-in").click();
  const zoomAfter = await page.evaluate(() => window.__mindMapDebug.state.zoom);
  await assertPage(zoomAfter > zoomBefore, "Zoom-in did not increase zoom");
  await page.locator("#zoom-reset").click();
  const zoomReset = await page.evaluate(() => ({
    zoom: window.__mindMapDebug.state.zoom,
    fit: window.__mindMapDebug.state.fitZoom,
    panX: window.__mindMapDebug.state.panX,
    panY: window.__mindMapDebug.state.panY,
  }));
  await assertPage(
    Math.abs(zoomReset.zoom - zoomReset.fit) < 0.001 &&
      zoomReset.panX === 0 &&
      zoomReset.panY === 0,
    "Reset view did not restore fit state",
  );

  const downloadPromise = page.waitForEvent("download");
  await page.locator("#export-markdown").click();
  const download = await downloadPromise;
  const downloadPath = await download.path();
  const markdown = await fs.readFile(downloadPath, "utf8");
  await assertPage(
    markdown.length > 15000 && Buffer.byteLength(markdown) > 25000,
    "Markdown export is unexpectedly small",
  );
  await assertPage(
    markdown.includes("## 02 数据工程与治理") &&
      markdown.includes("## 07 对齐、偏好与强化学习") &&
      markdown.includes("PPO"),
    "Markdown export is missing expected sections",
  );

  await assertPage(errors.length === 0, `Desktop console errors: ${errors.join("; ")}`);
  report.push({
    viewport: "desktop",
    initial,
    selected,
    expanded,
    collapsed,
    search,
    searched,
    zoomBefore,
    zoomAfter,
    markdownBytes: Buffer.byteLength(markdown),
    errors,
  });
  await context.close();
}

{
  const context = await browser.newContext({
    viewport: { width: 390, height: 844 },
    deviceScaleFactor: 1,
    isMobile: true,
    hasTouch: true,
  });
  const page = await context.newPage();
  const errors = [];
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("console", (message) => {
    if (message.type() === "error") errors.push(message.text());
  });

  await page.goto(pathToFileURL(htmlPath).href, { waitUntil: "load" });
  await page.waitForTimeout(500);
  const initial = await getMetrics(page);
  await assertPage(initial.mobileBranchNodes === 13, "Mobile map must contain 13 branches");
  await assertPage(initial.mobileMapDisplay !== "none", "Mobile map is hidden");
  await assertPage(initial.desktopMapDisplay === "none", "Desktop map should hide on mobile");
  await assertPage(
    initial.scrollWidth <= initial.clientWidth,
    "Mobile page has horizontal overflow",
  );
  await assertPage(
    initial.mobileNodeOverlapCount === 0,
    "Mobile branch cards overlap",
  );

  await page.screenshot({
    path: path.join(workspace, "llm-mindmap-mobile.png"),
    fullPage: false,
  });

  await page.locator('[data-mobile-branch-id="optimization"]').click();
  await page.waitForTimeout(700);
  await page.locator("#expand-all-groups").click();
  const selected = await page.evaluate(() => ({
    selectedBranch: window.__mindMapDebug.state.selectedBranch,
    title: document.querySelector(".detail-hero h2")?.textContent.trim(),
    groups: document.querySelectorAll(".group-card").length,
    openGroups: document.querySelectorAll(".group-body:not([hidden])").length,
    items: document.querySelectorAll(".tech-item").length,
    scrollWidth: document.documentElement.scrollWidth,
    clientWidth: document.documentElement.clientWidth,
  }));
  await assertPage(
    selected.selectedBranch === "optimization",
    "Mobile optimization branch did not select",
  );
  await assertPage(selected.title === "压缩、加速与推理优化", "Mobile title mismatch");
  await assertPage(selected.groups === 11, "Mobile group count mismatch");
  await assertPage(selected.openGroups === 11, "Mobile expand all failed");
  await assertPage(selected.items === 98, "Mobile item count mismatch");
  await assertPage(
    selected.scrollWidth <= selected.clientWidth,
    "Expanded mobile page has horizontal overflow",
  );

  await page.screenshot({
    path: path.join(workspace, "llm-mindmap-mobile-detail.png"),
    fullPage: false,
  });

  await page.locator("#search-input").fill("MCP");
  const mobileSearch = await page.evaluate(() => ({
    visible: !document.querySelector("#search-results").hidden,
    count: document.querySelectorAll(".search-result").length,
    left: document.querySelector("#search-results").getBoundingClientRect().left,
    right: document.querySelector("#search-results").getBoundingClientRect().right,
    width: innerWidth,
  }));
  await assertPage(mobileSearch.visible && mobileSearch.count > 0, "Mobile search failed");
  await assertPage(
    mobileSearch.left >= 0 && mobileSearch.right <= mobileSearch.width,
    "Mobile search panel is outside viewport",
  );

  await assertPage(errors.length === 0, `Mobile console errors: ${errors.join("; ")}`);
  report.push({
    viewport: "mobile",
    initial,
    selected,
    mobileSearch,
    errors,
  });
  await context.close();
}

await browser.close();
console.log(JSON.stringify(report, null, 2));
