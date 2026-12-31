import path from "node:path";
import { pathToFileURL } from "node:url";

const playwrightPath =
  "C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1112-737-0_26.1112.737.0_x64__3k8sg7r9htsxt/dependencies/node/node_modules/playwright/index.mjs";
const { chromium } = await import(pathToFileURL(playwrightPath).href);

const htmlPath = "D:/gx/AI/AI-infra/transformer-architecture.html";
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

  const metrics = await page.evaluate(() => {
    const article = document.querySelector(".article-content");
    const diagrams = [...document.querySelectorAll(".diagram-shell")];
    const rendered = diagrams.filter((figure) =>
      figure.querySelector('.mermaid svg:not([aria-roledescription="error"])'),
    );
    const math = document.querySelectorAll("mjx-container");
    const root = document.documentElement;

    return {
      title: document.title,
      h2: article.querySelectorAll("h2").length,
      h3: article.querySelectorAll("h3").length,
      diagrams: diagrams.length,
      renderedDiagrams: rendered.length,
      mathContainers: math.length,
      scrollWidth: root.scrollWidth,
      clientWidth: root.clientWidth,
      bodyHeight: document.body.scrollHeight,
      tocLinks: document.querySelectorAll(".toc-link").length,
    };
  });

  await page.screenshot({
    path: path.join("D:/gx/AI/AI-infra", `transformer-${viewport.name}.png`),
    fullPage: false,
  });

  console.log(JSON.stringify({ viewport: viewport.name, metrics, errors }, null, 2));
  await page.close();
}

await browser.close();
