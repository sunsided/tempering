# Demos

Live views of temper solvers, in a Cargo workspace of their own: Bevy and the browser
toolchain are heavy, and the main workspace (`no_std`, cross-built for Cortex-M) must never
depend on them. Everything engine-neutral lives in
[`temper-live`](../crates/temper-live) in the main workspace; the crates here only map it
onto an engine or a page.

| Crate | Contents |
|---|---|
| [`temper-bevy`](temper-bevy) | Bevy plugin: `Solver<S>` components advanced by a fixed or paced budget per frame, `SolverStatus` for HUDs, `Paused`, and `SolverFinished` / `SolverFailed` messages. Depends on `bevy_app`, `bevy_ecs` and `bevy_platform` only. |
| [`atlas-session`](atlas-session) | The `rectangle_packing` run packaged for the demos: a session from seed and proposal count, drawable layouts with overlaps flagged, packing figures. |
| [`bevy-atlas`](bevy-atlas) | Bevy app: the current and the best atlas layout drawn with gizmos, and a HUD. |
| [`web-atlas`](web-atlas) | The same in the browser: a 50 KB WebAssembly module and a canvas page in [`web-atlas/www`](web-atlas/www). |

Both apps show the HUD figures of the research report: current energy, best energy,
temperature, accepted and rejected proposals, work units per frame, and the solver time per
frame next to its target. The work-unit budget of each frame comes from
`temper_live::Pacer`, which follows a target time per frame from the measured throughput.
Pacing changes how many frames a run takes, never its path: seed 2026 with 2,000,000
proposals ends at the documented best energy of 370,840 (91.0 % fill) natively, in Bevy
and in the browser.

## Running

All commands from the repository root. With [Task](https://taskfile.dev), `task demos:bevy`,
`task demos:web:serve` and `task demos:check` do the same.

```sh
# Bevy, in a window. Space pauses, R restarts with the next seed, Up/Down change the
# solver time per frame. Arguments: SEED STEPS.
cargo run --release --manifest-path demos/Cargo.toml -p bevy-atlas -- 2026 2000000

# Browser. Needs the wasm32 target and wasm-bindgen-cli in the version pinned in
# demos/Cargo.toml.
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130 --locked
demos/web-atlas/build.sh
python3 -m http.server 8000 --directory demos/web-atlas/www   # then open localhost:8000

# Checks, as in .github/workflows/demos.yml
cargo clippy --manifest-path demos/Cargo.toml --workspace --all-targets -- -D warnings
cargo test --manifest-path demos/Cargo.toml --workspace --exclude bevy-atlas
```

The Bevy demo is built for X11 only, which keeps it free of system libraries at build time;
on Wayland it runs through XWayland. At run time it needs `libxkbcommon-x11` and a Vulkan or
OpenGL driver.

The minimum supported Rust version of this workspace is 1.97.1, the one of Bevy 0.20.
