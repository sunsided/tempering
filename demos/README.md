# Demos

Live views of tempering and femto solvers, in a Cargo workspace of their own: Bevy and the browser
toolchain are heavy, and the main workspace (`no_std`, cross-built for Cortex-M) must never
depend on them. Everything engine-neutral lives in
[`tempering::live`](../crates/tempering/src/live.rs) in the main workspace; the crates here only map it
onto an engine or a page.

| Crate | Contents |
|---|---|
| [`tempering-bevy`](tempering-bevy) | Published on [crates.io](https://crates.io/crates/tempering-bevy). Bevy plugin: `Solver<S>` components advanced by a fixed or paced budget per frame, `SolverStatus` for HUDs, `Paused`, and `SolverFinished` / `SolverFailed` messages. Depends on `bevy_app`, `bevy_ecs` and `bevy_platform` only. |
| [`atlas-session`](atlas-session) | The `rectangle_packing` run packaged for the demos: a session from seed and proposal count, drawable layouts with overlaps flagged, packing figures. |
| [`bridge-session`](bridge-session) | The `truss_bridge` run (annealing scored by a static `femto` solve) as a `tempering::live::Session`, with cumulative FEM counters, a re-analysis of the best design, and drawings with stresses and displacements. |
| [`bevy-atlas`](bevy-atlas) | Bevy app: the current and the best atlas layout drawn with gizmos, and a HUD. |
| [`web-atlas`](web-atlas) | The same in the browser: a 52 KB WebAssembly module and a canvas page in [`web-atlas/www`](web-atlas/www). |
| [`bevy-bridge`](bevy-bridge) | Bevy app: the truss bridge being designed, its structure on top and the FEM result below (tension and compression, deformed shape exaggerated forty times), and a HUD with the FEM iterations. |
| [`toolkit-cup`](toolkit-cup) | [game-toolkit](https://crates.io/crates/game-toolkit) app: hot liquid poured into a cold porcelain cup with a handle, transient heat conduction in a cut through cup and liquid (backward Euler, a `femto` conjugate gradient solve per step), drawn as a temperature field next to the mean temperatures over time. |
| [`toolkit-bridge`](toolkit-bridge) | game-toolkit app: a vehicle crossing a steel Pratt truss, every bar coloured by its axial stress, and the gusset plate of a selected joint as a plane-stress `femto` model loaded by the bar forces, drawn as a von Mises field. |
| [`web-bridge`](web-bridge) | The same in the browser: a 71 KB WebAssembly module and a canvas page in [`web-bridge/www`](web-bridge/www). |

Both apps show the HUD figures of the research report: current energy, best energy,
temperature, accepted and rejected proposals, work units per frame, and the solver time per
frame next to its target. The work-unit budget of each frame comes from
`tempering::live::Pacer`, which follows a target time per frame from the measured throughput.
Pacing changes how many frames a run takes, never its path. Seed 2026 ends at the
documented best energies natively, in Bevy and in the browser: 370,840 (91.0 % fill) for
the atlas with 2,000,000 proposals, 913.8 kg for the bridge with 40,000.

The bridge demos are the hybrid of the research report: annealing decides the discrete
structure, the finite element solve judges it. Only the FEM iteration count depends on
pacing: a frame that ends on a proposal too expensive for its work-unit budget has solved
that proposal once in vain, and the next frame solves it again.

<p>
  <img src="../docs/images/toolkit-cup.png" width="49%" alt="toolkit-cup: temperature field of the cup 45 seconds after pouring, with the mean temperatures over time">
  <img src="../docs/images/toolkit-bridge.png" width="49%" alt="toolkit-bridge: bar stresses of the Pratt truss under the vehicle, and the von Mises field of one gusset plate">
</p>

## Running

All commands from the repository root. With [Task](https://taskfile.dev), `task demos:bevy`,
`task demos:web:serve` (both take `DEMO=atlas` or `DEMO=bridge`) and `task demos:check` do
the same.

```sh
# Bevy, in a window. Space pauses, R restarts with the next seed, Up/Down change the
# solver time per frame, B switches the bridge between current and best design.
# Arguments: SEED STEPS.
cargo run --release --manifest-path demos/Cargo.toml -p bevy-atlas -- 2026 2000000
cargo run --release --manifest-path demos/Cargo.toml -p bevy-bridge -- 2026 40000

# Browser. Needs the wasm32 target and wasm-bindgen-cli in the version pinned in
# demos/Cargo.toml.
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130 --locked
demos/build-web.sh web-atlas      # or web-bridge
python3 -m http.server 8000 --directory demos/web-atlas/www   # then open localhost:8000

# Checks, as in .github/workflows/demos.yml. The smoke test serves both built pages, loads
# them in headless Chrome and fails on errors, a blank canvas or a run that does not advance.
(cd demos/smoke && npm ci && CHROME=/usr/bin/google-chrome npm run smoke)
(cd demos && cargo deny --all-features check)
cargo clippy --manifest-path demos/Cargo.toml --workspace --all-targets -- -D warnings
cargo test --manifest-path demos/Cargo.toml --workspace --exclude bevy-atlas --exclude bevy-bridge
```

```sh
# game-toolkit, in a window. Cup: P pours, Space pauses, Up/Down change the speed, R empties
# the cup. Bridge: drag the vehicle, click a joint (or Tab) to see its gusset plate.
# `--screenshot PATH` saves one frame and quits.
cargo run --release --manifest-path demos/Cargo.toml -p toolkit-cup
cargo run --release --manifest-path demos/Cargo.toml -p toolkit-bridge
```

The game-toolkit demos are native only. game-toolkit always links audio and gamepad input,
so building them (and therefore `cargo clippy --workspace` here) needs the ALSA, udev and
D-Bus headers: `libasound2-dev libudev-dev libdbus-1-dev pkg-config` on Debian and Ubuntu.
The cup's liquid conducts with ten times water's conductivity to stand in for convection;
both demos model a two-dimensional cut, per meter of depth.

The Bevy demo is built for X11 only, which keeps it free of system libraries at build time;
on Wayland it runs through XWayland. At run time it needs `libxkbcommon-x11` and a Vulkan or
OpenGL driver.

The minimum supported Rust version of this workspace is 1.97.1, the one of Bevy 0.20.
