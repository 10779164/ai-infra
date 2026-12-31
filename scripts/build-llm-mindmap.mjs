import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { mindMapData } from "./llm-mindmap-data.mjs";

const workspace = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(workspace, "..");
const templatePath = path.join(workspace, "llm-mindmap-template.html");
const outputPath = path.join(rootDir, "llm-lifecycle-mindmap.html");

const template = await fs.readFile(templatePath, "utf8");
const groups = mindMapData.branches.reduce(
  (count, branch) => count + branch.groups.length,
  0,
);
const items = mindMapData.branches.reduce(
  (count, branch) =>
    count +
    branch.groups.reduce((groupCount, group) => groupCount + group.items.length, 0),
  0,
);

const embeddedData = JSON.stringify(mindMapData)
  .replaceAll("<", "\\u003c")
  .replaceAll("\u2028", "\\u2028")
  .replaceAll("\u2029", "\\u2029");

const output = template
  .replaceAll("__MINDMAP_DATA__", embeddedData)
  .replaceAll("__BRANCH_COUNT__", String(mindMapData.branches.length))
  .replaceAll("__GROUP_COUNT__", String(groups))
  .replaceAll("__ITEM_COUNT__", String(items))
  .replaceAll("__UPDATED_DATE__", mindMapData.updated);

await fs.writeFile(outputPath, output, "utf8");

console.log(
  JSON.stringify(
    {
      output: outputPath,
      branches: mindMapData.branches.length,
      groups,
      items,
      nodes: 1 + mindMapData.branches.length + groups + items,
      bytes: Buffer.byteLength(output),
    },
    null,
    2,
  ),
);
