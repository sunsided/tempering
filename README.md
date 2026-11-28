# tempering

[![CI](https://github.com/sunsided/tempering/actions/workflows/ci.yml/badge.svg)](https://github.com/sunsided/tempering/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/sunsided/tempering/graph/badge.svg)](https://codecov.io/gh/sunsided/tempering)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)](#license)

Budgeted, allocation-free solvers in Rust, built to run the same way in a game loop, in a
browser and on a microcontroller. Two crate families share one set of execution contracts:

- **tempering**: simulated annealing, parallel tempering and related methods over reversible
  in-place moves.
- **femto**: small finite elements: element kernels, operators, budgeted linear solvers and
  soft-body dynamics.

Both are `#![no_std]`, never allocate in their default build, contain no `unsafe` code, and
advance by a deterministic budget, so a run can be sliced across frames without changing
its result.

## Who this is for

Anyone who has to find a good arrangement or a physically plausible shape, but can only spend
a fixed slice of work at a time and needs the same answer on every machine.

**The usual suspects.** Problems simulated annealing and finite elements are known for:

- Scheduling and timetabling: shifts, exams, sports fixtures, jobs onto machines.
- Packing and layout: texture atlases, sheet cutting, warehouse slots, facility siting
  ([`facility_refinement`](https://github.com/sunsided/tempering/tree/main/examples/facility_refinement)).
- Routing and ordering: delivery tours, pick paths, 2-opt and or-opt neighbourhoods
  ([`width_vs_annealing`](https://github.com/sunsided/tempering/tree/main/examples/width_vs_annealing)).
- Combinatorial models in QUBO form, sampled with annealing or parallel tempering
  (`tempering::qubo`).
- Structural analysis: stiffness, stress and deflection of trusses, beams and solids, and
  designs scored by them ([`truss_bridge`](https://github.com/sunsided/tempering/tree/main/examples/truss_bridge),
  [`fem_validation`](https://github.com/sunsided/tempering/tree/main/examples/fem_validation)).

**Game development.** The budget is the point: a solver gets a few hundred work units per
frame, never stalls the frame, and is paused, resumed or checkpointed with the game.

- Procedural generation that respects rules: dungeon rooms that connect and do not overlap
  ([`dungeon_incremental`](https://github.com/sunsided/tempering/tree/main/examples/dungeon_incremental)), key, door and treasure placement in a
  maze ([`maze_zones`](https://github.com/sunsided/tempering/tree/main/examples/maze_zones)), spawn points, loot tables, level pacing.
- Runtime texture and sprite atlas packing, including on the player's machine
  ([`rectangle_packing`](https://github.com/sunsided/tempering/tree/main/examples/rectangle_packing), live in the browser and in Bevy via
  [`demos/`](https://github.com/sunsided/tempering/tree/main/demos)).
- Tactical AI: squad formations against threat, cover and line of sight, re-planned while the
  game runs ([`tactical_formation`](https://github.com/sunsided/tempering/tree/main/examples/tactical_formation)).
- Soft bodies without a physics engine: ropes, cloth and jelly with XPBD, projective
  dynamics or hyperelastic tetrahedra that degrade instead of dropping frames
  ([`xpbd_scenes`](https://github.com/sunsided/tempering/tree/main/examples/xpbd_scenes), [`soft_body_tet`](https://github.com/sunsided/tempering/tree/main/examples/soft_body_tet)).
- Deterministic lockstep and replays: integer energies and portable generators give
  bit-identical runs on every platform, so peers and replay files agree on the result.
- Construction puzzles: the static FEM solve that scores designs in the bridge demo can
  just as well judge whether a player's bridge or tower holds, and show where it is stressed.

**Further afield.**

- On-device optimization on microcontrollers without an FPU or allocator: re-planning a
  timetable or a sensor schedule on a Cortex-M0 ([`embedded_fixed`](https://github.com/sunsided/tempering/tree/main/examples/embedded_fixed)).
- Control loops and robotics, where each tick has a hard work budget: footstep or grasp
  placement, formation flying, re-planning between control cycles.
- Digital twins: tracking material stiffness from measurements with a Kalman filter over
  FEM solves ([`kalman_stiffness`](https://github.com/sunsided/tempering/tree/main/examples/kalman_stiffness)), or bounding a deflection under
  uncertain loads ([`uncertain_loads`](https://github.com/sunsided/tempering/tree/main/examples/uncertain_loads)).
- Interactive design tools in the browser: layouts, seating plans or floor plans that
  improve while the user drags things around, at frame rate and in WebAssembly.
- Classic annealing territory that also fits the move-and-undo model: chip and FPGA
  placement, map label placement, graph drawing, keyboard layouts, lattice protein folding.

## What is different about the annealer

Most annealing crates ask for a new candidate state per iteration and evaluate it from
scratch. Here the caller owns one state and the problem describes small reversible moves:

- **Incremental.** The engine asks for the energy change of a move on the untouched state.
  A rejected proposal costs one delta evaluation and no mutation. The problem type is never
  cloned.
- **Transactional where it has to be.** A problem that can only score a move after making it
  implements `begin`, `commit` and `rollback` instead, and runs through the same annealer.
- **Budgeted.** `advance` runs as many proposals as a budget of steps, evaluations or
  problem-defined work units allows. A budget is never overdrawn. The work of a proposal is
  whatever its evaluation reports, so nothing is computed twice to name a price.
- **Integer or floating point.** With `i32` or `i64` energies the acceptance test is integer
  arithmetic with a fixed-point temperature: no floating-point code on a core without an
  FPU, and bit-identical runs on every target by construction.
- **Resumable and reproducible.** A run takes the same path no matter how it is sliced into
  budgets. All randomness comes from the `rand_core` generator the caller passes in.
- **Correct for asymmetric proposals.** Acceptance uses the Metropolis-Hastings ratio: in
  the log domain for floating-point energies, and in fixed point for integer energies.
- **Hard constraints without weights.** `Lexicographic<S, N>` energies compare level by
  level and are decided by the first level a move changes, each level at its own temperature.
- **More than annealing.** The acceptance rule is pluggable: threshold accepting and hill
  climbing run on the same state machine, with the same budgets and reproducibility. An
  adaptive schedule (Lam-Swartz) tunes the temperature from the observed acceptance rate.
- **Parallel tempering.** A fixed number of replicas on a temperature ladder, over a
  caller-provided array. The sequential run is the reference; an optional threaded executor
  (`std` feature) reproduces it bit for bit.
- **Observable without allocation.** A callback or a recorder over a caller-provided slice
  sees every decided proposal.
- **Portable generators included.** `tempering::rng` ships xoshiro256++, xoshiro128++ and
  SplitMix64 with documented output streams, so a seed means the same run everywhere.
- **Small.** `#![no_std]`, no allocator, no `unsafe`. Dependencies: `rand_core` and `libm`.

## Crates

Three library crates, each `no_std` by default. A subsystem without dependencies of its own
is a module; a cargo feature is used only where it pulls in another crate or `std`.

| Crate | | Contents |
|---|---|---|
| [`tempering-core`](https://github.com/sunsided/tempering/tree/main/crates/tempering-core) | [![crates.io](https://img.shields.io/crates/v/tempering-core.svg)](https://crates.io/crates/tempering-core) | `Budget`, `Work`, `Progress`, `StopReason`, the static `Error` enum, scratch-memory contracts |
| [`tempering`](https://github.com/sunsided/tempering/tree/main/crates/tempering) | [![crates.io](https://img.shields.io/crates/v/tempering.svg)](https://crates.io/crates/tempering) | `ReversibleProblem`, `TransactionalProblem`, `Energy` (`f32`, `f64`, `i32`, `i64`), `Proposal`, `HastingsProposal`, cooling schedules, the resumable `Annealer`, best-state tracking |
| [`femto`](https://github.com/sunsided/tempering/tree/main/crates/femto) | [![crates.io](https://img.shields.io/crates/v/femto.svg)](https://crates.io/crates/femto) | Finite element kernels: `Scalar` (`f32`, `f64`), quadrature, `Tri3`, `Tet4`, `Line2`, `Quad4`, `Hex8`, `Tri6`, `Quad8`, `Tet10` and their boundary cells, linear isotropic elasticity, Dirichlet masks, `MeshView`, operator contracts |
| [`tempering-bevy`](https://github.com/sunsided/tempering/tree/main/demos/tempering-bevy) | [![crates.io](https://img.shields.io/crates/v/tempering-bevy.svg)](https://crates.io/crates/tempering-bevy) | Bevy plugin: `Solver<S>` components advanced by a fixed or paced budget per frame, `SolverStatus` for HUDs, finish and failure messages. Lives in `demos/`, so Bevy never enters the `no_std` build |

### Modules and features

| Path | Feature | Contents |
|---|---|---|
| `tempering_core::gradient` | `gradient` | `Differentiable` and `HessianVector`, finite-difference checks, a budgeted resumable L-BFGS with box bounds, and `Refinement` of the continuous parameters of an annealed state |
| `tempering_core::search` | `search-core` | interoperability with the budgets of the planning-and-search crates |
| `tempering::moves` | | Reusable neighbourhood operators with exact undo: swap, relocate, 2-opt, or-opt, insert/remove, split/merge, rewiring, double-edge swap, Gaussian/Cauchy/uniform nudges; fixed-weight `Mix`; `path_delta` for tours |
| `tempering::factors` | | Factor-graph energies: `Factor`, `Incidence`, `FactorGraph` with delta evaluation derived from the graph, `AssignFrom` and `SwapTwo` proposals |
| `tempering::methods` | | Further methods on the kernel: generalized (Tsallis) annealing, Ingber's ASA, basin hopping, tabu search, population annealing, simulated quantum annealing |
| `tempering::live` | | Engine-neutral frame driver: a `Session` advanced by a budget per frame, HUD `Telemetry`, and a `Pacer` that sizes the work-unit budget to a target frame time |
| `tempering::nalgebra` | `nalgebra` | Anneal a function of an `SVector`: `Continuous` problem, `BoxStep` and `AxisStep` proposals |
| `tempering::qubo` | `qubo` | The annealing engine as a sampler for [`planning-qubo`](https://crates.io/crates/planning-qubo) models: `Annealing`, `Tempering`, `QuboState` with constant-time rejections, group moves for one-hot constraints; needs `alloc` |
| `femto::solve` | | `CsrView`, sparsity patterns and assembly, matrix-free diffusion and elasticity operators, budgeted resumable CG, MINRES and GMRES, Jacobi and IC(0) preconditioners |
| `femto::dynamics` | | Large-deformation solids on `Tet4` meshes: corotational, Stable Neo-Hookean and St. Venant–Kirchhoff materials, matrix-free Newton-CG with line search, implicit Euler and Newmark, symplectic Euler and velocity Verlet, all budgeted and resumable; with `gradient`, any objective as a `tempering_core::gradient` function |
| `femto::xpbd` | | Extended position-based dynamics: compliant `Distance`, `Volume` and `Attachment` constraints, tuples of constraint groups, ground planes with friction, substeps that degrade under a frame budget |
| `femto::pd` | | Projective dynamics on `Tet4` meshes: ARAP strain, spring and pin constraints, one constant SPD system per step solved with Jacobi-PCG, iterations that degrade under a frame budget |
| `femto::nalgebra` | `nalgebra` | Element matrices, nodal vectors and vertices as statically sized `nalgebra` types; `DMatrix` copies with `alloc` |
| `femto::glam` | `glam` | `Vec2`/`Vec3` vertex buffers as mesh nodes without copying, tensors as `glam` matrices |
| `femto::faer` | `faer` | assembled matrices as `faer` sparse matrices, sparse Cholesky and LU as direct alternatives to CG; needs `std` |

`tempering` and `femto` depend on `tempering-core` and not on each other.
[`tempering-qubo-arrayfire`](https://github.com/sunsided/tempering/tree/main/crates/tempering-qubo-arrayfire) is a fourth, separate crate because it
links the native ArrayFire library: a spike that computes energies and local fields of many `tempering::qubo` replicas as one batched dense matrix product on ArrayFire, against the sparse CPU path; optional, needs `libaf` for the device path.

## Examples

| Example | Shows |
|---|---|
| [`rectangle_packing`](https://github.com/sunsided/tempering/tree/main/examples/rectangle_packing) | annealing with delta energies and work budgets |
| [`dungeon_incremental`](https://github.com/sunsided/tempering/tree/main/examples/dungeon_incremental) | incremental energy terms in a dungeon layout |
| [`maze_zones`](https://github.com/sunsided/tempering/tree/main/examples/maze_zones) | placing entrance, exit, key, door, treasures and spawners on an [`amaze`](https://crates.io/crates/amaze) maze; tabu search as a second solver |
| [`tactical_formation`](https://github.com/sunsided/tempering/tree/main/examples/tactical_formation) | a twelve-unit squad against threat, cover, line of sight, spacing and cohesion, annealed in frame budgets; basin hopping as a second solver |
| [`embedded_fixed`](https://github.com/sunsided/tempering/tree/main/examples/embedded_fixed) | integer annealing on a Cortex-M0 without an allocator |
| [`fem_validation`](https://github.com/sunsided/tempering/tree/main/examples/fem_validation) | patch tests and convergence orders for every element, a manufactured heat problem and a cantilever for `femto` and `femto::solve` |
| [`facility_refinement`](https://github.com/sunsided/tempering/tree/main/examples/facility_refinement) | annealing a facility layout, then refining the depot positions with L-BFGS |
| [`xpbd_scenes`](https://github.com/sunsided/tempering/tree/main/examples/xpbd_scenes) | a rope, a cloth and a soft body with `femto::xpbd`, with and without a frame budget |
| [`soft_body_tet`](https://github.com/sunsided/tempering/tree/main/examples/soft_body_tet) | a soft cantilever with `femto::dynamics`: Stable Neo-Hookean, implicit time stepping, frame budgets |
| [`pd_cantilever`](https://github.com/sunsided/tempering/tree/main/examples/pd_cantilever) | a soft cantilever with `femto::pd`, checked against Newton on the corotational material |
| [`kalman_stiffness`](https://github.com/sunsided/tempering/tree/main/examples/kalman_stiffness) | tracking the stiffness of two cantilever regions with an unscented Kalman filter from [`minikalman`](https://crates.io/crates/minikalman), one `femto` solve per sigma point |
| [`uncertain_loads`](https://github.com/sunsided/tempering/tree/main/examples/uncertain_loads) | enclosing the tip displacement of a `femto` cantilever under uncertain loads and stiffness with a sparse polynomial zonotope from [`polyzonotope`](https://crates.io/crates/polyzonotope) |
| [`width_vs_annealing`](https://github.com/sunsided/tempering/tree/main/examples/width_vs_annealing) | one courier problem, two solvers: width-based search from [`width-search`](https://crates.io/crates/width-search) against `tempering`, compared on plan cost and work |
| [`truss_bridge`](https://github.com/sunsided/tempering/tree/main/examples/truss_bridge) | both halves together: `tempering` anneals a bridge's topology, joints and sections, `femto` scores each design with a static solve |

## Demos

[`demos/`](https://github.com/sunsided/tempering/tree/main/demos) is a separate Cargo
workspace, so that Bevy and the browser toolchain never enter the default build. It holds
`tempering-bevy`, the Bevy plugin, and two live demos, each as a Bevy app and in the browser:
the texture atlas, and the truss bridge with its FEM stress overlay. Two more `femto` demos
draw with [game-toolkit](https://crates.io/crates/game-toolkit): a cold cup heated by the hot
drink poured into it, and the bar and joint stresses of a steel truss bridge under a moving
load. [demos/README.md](https://github.com/sunsided/tempering/blob/main/demos/README.md)
has the commands.

<p>
  <img src="https://raw.githubusercontent.com/sunsided/tempering/main/docs/images/toolkit-cup.png" width="49%" alt="toolkit-cup: temperature field of a porcelain cup with a handle, 45 seconds after hot liquid was poured in, next to the mean temperatures of cup and liquid over time">
  <img src="https://raw.githubusercontent.com/sunsided/tempering/main/docs/images/toolkit-bridge.png" width="49%" alt="toolkit-bridge: a steel Pratt truss under a moving 200 kN load, bars coloured by tension and compression, and the von Mises stress field of one gusset plate">
</p>

## Working with the planning-and-search crates

The integrations with the [planning-and-search](https://sunsided.github.io/planning-and-search/)
crates are optional. No core crate depends on them in its default build.

- **Budgets.** With the `search-core` feature of `tempering-core`, a `Budget` is a
  `search_core::Budget<Work>`, and `tempering_core::search::advance_under` runs a budgeted solver
  under any `search-core` budget.
  [docs/search-core-alignment.md](https://github.com/sunsided/tempering/blob/main/docs/search-core-alignment.md)
  compares the two budget models.
- **QUBO sampling.** `tempering::qubo` implements the `Sampler` interface of `planning-qubo` with
  simulated annealing and parallel tempering. Given the exactly-one groups of an encoded
  problem (`Groups`), both also propose moves that reassign or exchange choices without
  breaking a constraint, so a large penalty weight no longer walls the optimum off.
  `cargo run --release -p tempering --features qubo --example qubo_assignment` encodes an assignment problem,
  samples it with and without group moves and decodes the plans;
  `cargo bench -p tempering --features qubo --bench samplers` measures the proposal
  throughput.

## A frame-budgeted run

```rust,ignore
let mut annealer = Annealer::new(Geometric::new(2.0, 0.99)?, &world)?.with_step_limit(20_000);

// Once per frame: at most 500 work units, then hand control back.
let mut frame = Budget::WorkUnits(500);
let progress = annealer.advance(&mut world, &mut proposal, &mut rng, &mut frame)?;

if progress.stop == StopReason::Completed {
    // done; annealer.state().best_energy holds the best energy seen
}
```

The crate documentation of `tempering` has a complete, compiling example.

## Determinism

Decisions are a function of the initial state, the schedule, the proposal and the random
number generator. Bit-identical runs across targets additionally need a generator with a
portable output stream, and one of two things: integer energies, for which every operation
of the annealer is integer arithmetic, or floating-point energies whose arithmetic is exact,
such as integer-valued floats. In the floating-point path, logarithms come from the pure-Rust
`libm` on every target.

Floating-point energies that are not integer-valued accumulate rounding error in the tracked
energy. `Annealer::resync` replaces it with a fresh evaluation, and
`Annealer::with_resync_interval` does that every N proposals. It is off unless asked for.

## Development

With [Task](https://taskfile.dev) installed, `task ci` runs everything CI runs; `task --list`
shows the rest, such as `task build:cross` for the bare-metal and WebAssembly targets.
Without it:

```sh
cargo test --workspace --all-features
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo build -p tempering -p femto --target thumbv6m-none-eabi
```

See [CONTRIBUTING.md](https://github.com/sunsided/tempering/blob/main/CONTRIBUTING.md) for branches, commits and reviews.

Slower checks run nightly, and each has a task: [docs/verification.md](https://github.com/sunsided/tempering/blob/main/docs/verification.md)
lists what the Kani proofs, fuzz targets, mutation tests, Miri and the benchmark comparison
cover.

The minimum supported Rust version is 1.85; [docs/msrv.md](https://github.com/sunsided/tempering/blob/main/docs/msrv.md) says when it may
change. Design decisions are recorded in [docs/adr](https://github.com/sunsided/tempering/blob/main/docs/adr/README.md), and the (not yet
switched on) release process in [docs/release.md](https://github.com/sunsided/tempering/blob/main/docs/release.md).

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](https://github.com/sunsided/tempering/blob/main/LICENSE-APACHE) or
  <https://www.apache.org/licenses/LICENSE-2.0>)
- MIT license ([LICENSE-MIT](https://github.com/sunsided/tempering/blob/main/LICENSE-MIT) or <https://opensource.org/licenses/MIT>)

at your option. The crates are not published yet; [docs/release.md](https://github.com/sunsided/tempering/blob/main/docs/release.md)
describes how releases are switched on.

The examples (`examples/` and each crate's `examples/` directory) are dedicated to the public
domain under [CC0-1.0](https://github.com/sunsided/tempering/blob/main/LICENSES/CC0-1.0.txt), so their code can be copied into any project
without attribution.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion
in this work by you, as defined in the Apache-2.0 license, shall be dual licensed as above,
without any additional terms or conditions.
