# 0015. Three library crates; modules for subsystems, features for dependencies

Status: Accepted
Date: 2026-11-28

## Context

By the end of the first roadmap the workspace had 19 library crates: one per layer of the
finite element stack, one per family of moves or methods, one per math adapter. Most of
them had no dependency of their own beyond their siblings, so the split bought little
compile-time isolation and cost a long dependency list in every example, a release train of
14 crates, and a crate boundary to cross for every small change.

## Decision

- Keep three library crates: `temper-core` (shared contracts), `temper-san` (annealing) and
  `femto` (finite elements). `temper-san` and `femto` depend on `temper-core`, never on
  each other ([0001](0001-separate-annealing-and-fem-crates.md)).
- A subsystem without dependencies of its own is a module, always compiled:
  `temper_san::{moves, factors, methods, live}`, `femto::{solve, dynamics, xpbd, pd}`.
- A cargo feature exists only where it pulls in another crate or `std`: `nalgebra` and `qubo`
  in `temper-san`; `nalgebra`, `glam` and `faer` (implies `std`) in `femto`; `gradient` and
  `search-core` in `temper-core`. The external math crates stay adapters
  ([0009](0009-internal-dense-kernels-external-adapters.md)); they are optional features
  now instead of crates.
- The gradient contracts and L-BFGS live in `temper-core` behind `gradient`, because both
  families use them ([0012](0012-shared-abstractions-need-two-implementations.md)) and
  putting them in `temper-san` would make `femto` depend on the annealer.
- A crate stays separate only for a hard reason: a native library (`temper-qubo-arrayfire`)
  or an engine (`temper-bevy` in `demos/`, [0011](0011-engine-integration-outside-core.md)).

## Consequences

- A clean build of `femto` or `temper-san` compiles more code in one unit; with default
  features both still build in a few seconds.
- The feature matrix stays small, because only external dependencies are gated. The
  bare-metal build no longer excludes a std-only crate: `faer` is off by default.
- Kani, Miri and cargo-mutants run per crate, so they now cover whole crates; Miri skips
  the modules it did not cover before, and cargo-mutants enables all features so the QUBO
  state is compiled.
- The later repository split ([0014](0014-one-workspace-until-core-is-published.md)) moves
  one crate, `femto`, instead of nine.
