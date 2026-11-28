// Drives the WebAssembly bridge optimizer from requestAnimationFrame and draws what it reports.
// The Rust side never reads a clock: this page measures each frame and reports the time
// back, and the pacer in `temper_san::live` turns that into the next frame's work budget.

import init, { BridgeDemo } from "./pkg/web_bridge.js";

const TARGETS_MS = [0.5, 1, 2, 4, 8, 16];
const HISTORY = 480;
const LINE = 12;
const JOINT = 6;
const PIN = 1;
const ROLLER = 2;
const CONNECTED = 4;
const EXAGGERATION = 40;

// World window in meters: the 12 m span, the 4 m grid and the joint offsets, with margins.
const WORLD = { left: -1.2, right: 13.2, bottom: -1.6, top: 5.0 };

const element = (id) => document.getElementById(id);
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

const state = { demo: null, paused: false, history: [] };

function create() {
  const seed = Number(element("seed").value) >>> 0;
  const steps = Number(element("steps").value);
  state.demo?.free();
  state.demo = new BridgeDemo(seed, steps, targetMs());
  state.history = [];
}

function targetMs() {
  return TARGETS_MS[Number(element("target").value)];
}

function showBest() {
  return element("which").value === "best";
}

function tick() {
  const demo = state.demo;

  if (!state.paused && !demo.complete) {
    const started = performance.now();
    demo.advance();
    demo.recordTime(performance.now() - started);
    remember(demo);
  }

  const best = showBest();
  const lines = demo.lines(best);
  const joints = demo.joints(best);
  drawStructure(element("structure"), lines, joints);
  drawStress(element("stress"), lines, joints);
  drawHistory(element("history"));
  showFigures(demo);
  requestAnimationFrame(tick);
}

function remember(demo) {
  state.history.push({ energy: demo.energy, best: demo.bestEnergy, temperature: demo.temperature });

  if (state.history.length > HISTORY) {
    state.history = state.history.filter((_, index) => index % 2 === 0);
  }
}

function projection(canvas) {
  const scale = Math.min(
    canvas.width / (WORLD.right - WORLD.left),
    canvas.height / (WORLD.top - WORLD.bottom),
  );
  const offsetX = (canvas.width - scale * (WORLD.right - WORLD.left)) / 2;
  const offsetY = (canvas.height - scale * (WORLD.top - WORLD.bottom)) / 2;

  return {
    scale,
    x: (meters) => offsetX + (meters - WORLD.left) * scale,
    y: (meters) => offsetY + (WORLD.top - meters) * scale,
  };
}

function widthOf(area, scale) {
  // 10, 20 and 40 cm² become about 2, 3.5 and 6 px on a 60 px/m canvas.
  return Math.max(1, Math.sqrt(area / 10e-4) * 2 * (scale / 60));
}

function drawStructure(canvas, lines, joints) {
  const context = canvas.getContext("2d");
  const view = projection(canvas);
  context.clearRect(0, 0, canvas.width, canvas.height);
  context.lineCap = "round";

  for (let index = 0; index < lines.length; index += LINE) {
    const [x0, y0, x1, y1, , , , , area, , , steel] = lines.subarray(index, index + LINE);
    context.strokeStyle = css(steel ? "--steel" : "--aluminium");
    context.lineWidth = widthOf(area, view.scale);
    context.beginPath();
    context.moveTo(view.x(x0), view.y(y0));
    context.lineTo(view.x(x1), view.y(y1));
    context.stroke();
  }

  drawJoints(context, view, joints);
}

function drawJoints(context, view, joints) {
  for (let index = 0; index < joints.length; index += JOINT) {
    const [x, y, , , load, flags] = joints.subarray(index, index + JOINT);
    const px = view.x(x);
    const py = view.y(y);

    if (flags & CONNECTED) {
      context.fillStyle = css("--text");
      context.beginPath();
      context.arc(px, py, 2.5, 0, 2 * Math.PI);
      context.fill();
    }

    if (flags & PIN) {
      drawSupport(context, px, py, false);
    }

    if (flags & ROLLER) {
      drawSupport(context, px, py, true);
    }

    if (load > 0) {
      drawLoad(context, px, py);
    }
  }
}

function drawSupport(context, px, py, roller) {
  const size = 10;
  context.strokeStyle = css("--muted");
  context.lineWidth = 1.5;
  context.beginPath();
  context.moveTo(px, py + 3);
  context.lineTo(px - size, py + 3 + size * 1.4);
  context.lineTo(px + size, py + 3 + size * 1.4);
  context.closePath();
  context.stroke();

  if (roller) {
    for (const dx of [-6, 0, 6]) {
      context.beginPath();
      context.arc(px + dx, py + 3 + size * 1.4 + 4, 3, 0, 2 * Math.PI);
      context.stroke();
    }
  }
}

function drawLoad(context, px, py) {
  // A downward arrow ending just above the loaded joint.
  context.strokeStyle = css("--load");
  context.fillStyle = css("--load");
  context.lineWidth = 2;
  context.beginPath();
  context.moveTo(px, py - 32);
  context.lineTo(px, py - 12);
  context.stroke();
  context.beginPath();
  context.moveTo(px, py - 4);
  context.lineTo(px - 5, py - 13);
  context.lineTo(px + 5, py - 13);
  context.closePath();
  context.fill();
}

function drawStress(canvas, lines, joints) {
  const context = canvas.getContext("2d");
  const view = projection(canvas);
  context.clearRect(0, 0, canvas.width, canvas.height);
  context.lineCap = "round";

  drawDeformed(context, view, lines);

  for (let index = 0; index < lines.length; index += LINE) {
    const [x0, y0, x1, y1, , , , , area, stress, utilization] = lines.subarray(index, index + LINE);
    const width = widthOf(area, view.scale);

    if (utilization > 1) {
      context.globalAlpha = 0.35;
      context.strokeStyle = css("--overlapping");
      context.lineWidth = width + 8;
      segment(context, view, x0, y0, x1, y1);
    }

    context.globalAlpha = 0.15 + 0.85 * Math.min(utilization, 1);
    context.strokeStyle = css(stress > 0 ? "--tension" : "--compression");
    context.lineWidth = width;
    segment(context, view, x0, y0, x1, y1);
  }

  context.globalAlpha = 1;
  drawJoints(context, view, joints);
}

function drawDeformed(context, view, lines) {
  context.strokeStyle = css("--deformed");
  context.lineWidth = 1;
  context.setLineDash([4, 4]);

  for (let index = 0; index < lines.length; index += LINE) {
    const [x0, y0, x1, y1, dx0, dy0, dx1, dy1] = lines.subarray(index, index + LINE);
    segment(context, view,
      x0 + EXAGGERATION * dx0, y0 + EXAGGERATION * dy0,
      x1 + EXAGGERATION * dx1, y1 + EXAGGERATION * dy1);
  }

  context.setLineDash([]);
}

function segment(context, view, x0, y0, x1, y1) {
  context.beginPath();
  context.moveTo(view.x(x0), view.y(y0));
  context.lineTo(view.x(x1), view.y(y1));
  context.stroke();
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
  const span = Math.max(...logs) - low || 1;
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
const precise = new Intl.NumberFormat("en-US", { maximumFractionDigits: 3, minimumFractionDigits: 3 });

function showFigures(demo) {
  const status = demo.complete ? "done" : state.paused ? "paused" : "annealing";
  const rows = [
    ["Status", status],
    ["Step", `${integer.format(demo.step)} of ${integer.format(demo.steps)}`],
    ["Energy", `${decimal.format(demo.energy)} kg`],
    ["Best energy", `${decimal.format(demo.bestEnergy)} kg`],
    ["Temperature", `${decimal.format(demo.temperature)} kg`],
    ["Accepted / rejected", `${integer.format(demo.accepted)} / ${integer.format(demo.rejected)}`],
    ["Mass / members", `${integer.format(demo.mass)} kg / ${demo.members}`],
    ["Compliance", `${integer.format(demo.compliance)} J`],
    ["Overstress / defects", `${precise.format(demo.overstress)} / ${demo.defects}`],
    ["Peak deflection", `${decimal.format(1000 * demo.peakDisplacement(showBest()))} mm`],
    ["FEM solves / frame", integer.format(demo.frameFemSolves)],
    ["FEM iterations / frame", integer.format(demo.frameFemIterations)],
    ["FEM iterations total", integer.format(demo.femIterations)],
    ["Work units / frame", integer.format(demo.frameWorkUnits)],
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
  element("exaggeration").textContent = EXAGGERATION;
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
