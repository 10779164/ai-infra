import path from "node:path";
import { pathToFileURL } from "node:url";

const playwrightPath =
  "C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1112-737-0_26.1112.737.0_x64__3k8sg7r9htsxt/dependencies/node/node_modules/playwright/index.mjs";
const { chromium } = await import(pathToFileURL(playwrightPath).href);

const htmlPath = "D:/gx/AI/AI-infra/transformer-attention-complete.html";
const browser = await chromium.launch({ headless: true, channel: "msedge" });

for (const viewport of [
  { name: "desktop", width: 1440, height: 1000 },
  { name: "mobile", width: 390, height: 844 },
]) {
  const page = await browser.newPage({
    viewport: { width: viewport.width, height: viewport.height },
    deviceScaleFactor: 1,
  });
  const errors = [];
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("console", (message) => {
    if (message.type() === "error") errors.push(message.text());
  });

  await page.goto(pathToFileURL(htmlPath).href, { waitUntil: "load" });
  await page.waitForTimeout(5000);

  await page.screenshot({
    path: path.join(
      "D:/gx/AI/AI-infra",
      `attention-${viewport.name}-top.png`,
    ),
    fullPage: false,
  });

  const metrics = await page.evaluate(() => {
    const article = document.querySelector(".article-content");
    const math = document.querySelectorAll("mjx-container");
    const root = document.documentElement;

    return {
      title: document.title,
      h2: article.querySelectorAll("h2").length,
      h3: article.querySelectorAll("h3").length,
      mathContainers: math.length,
      visualCards: document.querySelectorAll(".visual-card").length,
      flowCards: document.querySelectorAll(".flow-track").length,
      headCards: document.querySelectorAll(".head-card").length,
      quizQuestions: document.querySelectorAll(".quiz-question").length,
      pythonBlocks: document.querySelectorAll("code.language-python").length,
      tables: document.querySelectorAll("table").length,
      customTokensLeft: document.body.innerText.includes("CUSTOMHTMLTOKEN"),
      mathTokensLeft: document.body.innerText.includes("MATHBLOCKTOKEN"),
      scrollWidth: root.scrollWidth,
      clientWidth: root.clientWidth,
      bodyHeight: document.body.scrollHeight,
      tocLinks: document.querySelectorAll(".toc-link").length,
    };
  });

  if (viewport.name === "desktop") {
    for (const [selector, name] of [
      [".heatmap-card", "heatmap"],
      [".head-grid", "heads"],
      [".gqa-card", "gqa"],
      [".cache-card", "cache"],
      [".summary-card", "summary"],
    ]) {
      await page.locator(selector).screenshot({
        path: path.join("D:/gx/AI/AI-infra", `attention-${name}.png`),
      });
    }

    await page.locator(".quiz-question").nth(0).locator('input[value="1"]').check();
    await page.locator(".quiz-question").nth(1).locator('input[value="1"]').check();
    await page.locator(".quiz-question").nth(2).locator('input[value="0"]').check();
    await page.locator(".quiz-question").nth(3).locator('input[value="1"]').check();
    await page.locator("[data-quiz-submit]").click();
    metrics.quizCount = await page.locator("[data-quiz-count]").textContent();
    metrics.quizResult = await page.locator("[data-quiz-result]").textContent();
  }

  console.log(JSON.stringify({ viewport: viewport.name, metrics, errors }, null, 2));
  await page.close();
}

await browser.close();
