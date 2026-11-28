// Smoke test of the browser demos: serves each built page, loads it in headless Chromium
// and checks that the WebAssembly module starts, the run advances from frame to frame, the
// canvases are drawn and nothing is logged as an error.
//
//   demos/build-web.sh web-atlas && demos/build-web.sh web-bridge
//   cd demos/smoke && npm ci && CHROME=/usr/bin/google-chrome npm run smoke
//
// CHROME names the browser binary; playwright-core downloads none of its own.

import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { extname, join, normalize, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright-core";

const DEMOS = resolve(fileURLToPath(import.meta.url), "../..");

const PAGES = [
  { crate: "web-atlas", canvas: "current" },
  { crate: "web-bridge", canvas: "structure" },
];

const TYPES = {
  ".html": "text/html",
  ".js": "text/javascript",
  ".css": "text/css",
  ".wasm": "application/wasm",
};

// Serves the files below `root`, and nothing outside it.
function serve(root) {
  const server = createServer(async (request, response) => {
    const path = new URL(request.url, "http://localhost").pathname;
    const file = normalize(join(root, path === "/" ? "index.html" : path));

    if (!file.startsWith(root)) {
      response.writeHead(403).end();
      return;
    }

    try {
      const body = await readFile(file);
      response.writeHead(200, { "content-type": TYPES[extname(file)] ?? "application/octet-stream" });
      response.end(body);
    } catch {
      response.writeHead(404).end();
    }
  });

  return new Promise((done) => server.listen(0, "127.0.0.1", () => done(server)));
}

// Returns the step count the page's HUD shows.
async function step(page) {
  const text = await page.locator("#figures").innerText();
  const match = /Step\s+([\d,]+) of/.exec(text);

  return match ? Number(match[1].replaceAll(",", "")) : -1;
}

// Returns the number of non-transparent pixels of a canvas.
function inked(page, id) {
  return page.evaluate((canvasId) => {
    const canvas = document.getElementById(canvasId);
    const pixels = canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height).data;
    let count = 0;

    for (let index = 3; index < pixels.length; index += 4) {
      count += pixels[index] > 0 ? 1 : 0;
    }

    return count;
  }, id);
}

// Loads one demo page and returns the problems found, empty if it works.
async function check(browser, { crate, canvas }) {
  const server = await serve(join(DEMOS, crate, "www"));
  const page = await browser.newPage();
  const problems = [];

  page.on("pageerror", (error) => problems.push(`page error: ${error.message}`));
  page.on("console", (message) => {
    if (message.type() === "error") {
      problems.push(`console error: ${message.text()}`);
    }
  });

  try {
    await page.goto(`http://127.0.0.1:${server.address().port}/`);
    await page.waitForFunction(() => /Step/.test(document.getElementById("figures").textContent), null, { timeout: 15000 });

    const first = await step(page);
    await page.waitForTimeout(1000);
    const second = await step(page);
    const pixels = await inked(page, canvas);

    if (!(second > first && first >= 0)) {
      problems.push(`the run did not advance: step ${first}, one second later ${second}`);
    }

    if (pixels === 0) {
      problems.push(`canvas #${canvas} is blank`);
    }

    console.log(`${crate}: step ${first} -> ${second}, ${pixels} pixels drawn`);
  } catch (error) {
    problems.push(String(error));
  } finally {
    await page.close();
    server.close();
  }

  return problems.map((problem) => `${crate}: ${problem}`);
}

const browser = await chromium.launch({ executablePath: process.env.CHROME, args: ["--no-sandbox"] });
const problems = [];

for (const page of PAGES) {
  problems.push(...(await check(browser, page)));
}

await browser.close();

if (problems.length > 0) {
  console.error(problems.join("\n"));
  process.exit(1);
}
