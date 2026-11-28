// Drives the WebAssembly annealer from requestAnimationFrame and draws what it reports.
// The Rust side never reads a clock: this page measures each frame and reports the time
// back, and the pacer in `temper_san::live` turns that into the next frame's work budget.

import init, { AtlasDemo } from "./pkg/web_atlas.js";

const TARGETS_MS = [0.5, 1, 2, 4, 8, 16];
const HISTORY = 480;
const OVERLAPPING = 1;
const OVERFLOWING = 2;

const element = (id) => document.getElementById(id);
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

const state = {
  demo: null,
  paused: false,
  history: [],
};

function create() {
  const seed = Number(element("seed").value) >>> 0;
  const steps = Number(element("steps").value);
  state.demo?.free();
  state.demo = new AtlasDemo(seed, steps, targetMs());
  state.history = [];
}

function targetMs() {
  return TARGETS_MS[Number(element("target").value)];
}

function tick() {
  const demo = state.demo;

  if (!state.paused && !demo.complete) {
    const started = performance.now();
    demo.advance();
    demo.recordTime(performance.now() - started);
    remember(demo);
  }

  drawLayout(element("current"), demo.rects(false), demo.atlasSize);
  drawLayout(element("best"), demo.rects(true), demo.atlasSize);
  drawHistory(element("history"));
  showFigures(demo);
  requestAnimationFrame(tick);
}

function remember(demo) {
  state.history.push({
    energy: demo.energy,
    best: demo.bestEnergy,
    temperature: demo.temperature,
  });

  if (state.history.length > HISTORY) {
    // Keep the whole run visible: halve the resolution instead of dropping the start.
    state.history = state.history.filter((_, index) => index % 2 === 0);
  }
}

function drawLayout(canvas, rects, atlasSize) {
  const context = canvas.getContext("2d");
  const scale = canvas.width / atlasSize;
  const colors = {
    placed: css("--placed"),
    overlapping: css("--overlapping"),
    overflowing: css("--overflowing"),
  };

  context.clearRect(0, 0, canvas.width, canvas.height);
  context.strokeStyle = css("--frame");
  context.lineWidth = 1;
  context.strokeRect(0.5, 0.5, canvas.width - 1, canvas.height - 1);

  for (let index = 0; index < rects.length; index += 5) {
    const [x, y, width, height, flags] = rects.subarray(index, index + 5);
    const color = flags & OVERLAPPING ? colors.overlapping
      : flags & OVERFLOWING ? colors.overflowing
      : colors.placed;

    context.fillStyle = color + "55";
    context.strokeStyle = color;
    context.fillRect(x * scale, y * scale, width * scale, height * scale);
    context.strokeRect(x * scale + 0.5, y * scale + 0.5, width * scale - 1, height * scale - 1);
  }
}

function drawHistory(canvas) {
  const context = canvas.getContext("2d");
  context.clearRect(0, 0, canvas.width, canvas.height);

  if (state.history.length < 2) {
    return;
  }

  const energies = state.history.flatMap((sample) => [sample.energy, sample.best]);
  drawSeries(context, canvas, "energy", "--energy", energies);
  drawSeries(context, canvas, "best", "--best", energies);
  drawSeries(context, canvas, "temperature", "--temperature",
    state.history.map((sample) => sample.temperature));
}

function drawSeries(context, canvas, key, color, range) {
  const logs = range.filter((value) => value > 0).map(Math.log);
  const low = Math.min(...logs);
  const high = Math.max(...logs);
  const span = high - low || 1;
  const step = canvas.width / (state.history.length - 1);
  const pad = 4;

  context.strokeStyle = css(color);
  context.lineWidth = 1.5;
  context.beginPath();

  state.history.forEach((sample, index) => {
    const value = Math.log(Math.max(sample[key], Number.MIN_VALUE));
    const y = pad + (1 - (value - low) / span) * (canvas.height - 2 * pad);
    if (index === 0) {
      context.moveTo(0, y);
    } else {
      context.lineTo(index * step, y);
    }
  });

  context.stroke();
}

const integer = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });
const decimal = new Intl.NumberFormat("en-US", { maximumFractionDigits: 2, minimumFractionDigits: 2 });
const percent = new Intl.NumberFormat("en-US", { style: "percent", maximumFractionDigits: 1 });

function showFigures(demo) {
  const status = demo.complete ? "done" : state.paused ? "paused" : "annealing";
  const rows = [
    ["Status", status],
    ["Step", `${integer.format(demo.step)} of ${integer.format(demo.steps)}`],
    ["Energy", integer.format(demo.energy)],
    ["Best energy", integer.format(demo.bestEnergy)],
    ["Temperature", decimal.format(demo.temperature)],
    ["Accepted / rejected", `${integer.format(demo.accepted)} / ${integer.format(demo.rejected)}`],
    ["Overlap / overflow", `${integer.format(demo.overlap)} / ${integer.format(demo.overflow)} px²`],
    ["Fill of bounding box", percent.format(demo.fill)],
    ["Work units / frame", integer.format(demo.frameWorkUnits)],
    ["Proposals / frame", `${integer.format(demo.frameProposals)} (${percent.format(demo.frameAcceptance)} accepted)`],
    ["Solver time / frame", `${decimal.format(demo.frameMs)} ms (target ${demo.targetMs} ms)`],
  ];

  element("figures").replaceChildren(...rows.flatMap(([term, value]) => {
    const dt = document.createElement("dt");
    const dd = document.createElement("dd");
    dt.textContent = term;
    dd.textContent = value;
    return [dt, dd];
  }));
  element("progress-bar").style.width = `${100 * demo.progress}%`;
}

function wire() {
  element("restart").addEventListener("click", create);
  element("steps").addEventListener("change", create);
  element("seed").addEventListener("change", create);
  element("next").addEventListener("click", () => {
    element("seed").value = (Number(element("seed").value) + 1) >>> 0;
    create();
  });
  element("pause").addEventListener("click", () => {
    state.paused = !state.paused;
    element("pause").textContent = state.paused ? "Resume" : "Pause";
  });
  element("target").addEventListener("input", () => {
    element("target-label").textContent = `${targetMs()} ms`;
    state.demo.setTargetMs(targetMs());
  });
}

async function main() {
  try {
    await init();
    wire();
    create();
    requestAnimationFrame(tick);
  } catch (error) {
    element("error").hidden = false;
    element("error").textContent = `The demo failed to start: ${error}`;
    throw error;
  }
}

main();
