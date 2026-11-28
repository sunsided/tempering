# 0017. The shared contracts crate is named `tempering-core`

Status: Accepted
Date: 2026-11-28

## Context

[0016](0016-annealing-crate-name.md) kept `temper-core` as the name of the shared contracts
crate. That name is registered on crates.io by an unrelated project, so the crate cannot be
published under it. The crates also fall into two families, annealing and finite elements, and
the names should say which family a crate belongs to.

## Decision

- Rename `temper-core` to `tempering-core` (Rust path `tempering_core::`). It belongs to the
  annealing family; `femto` keeps depending on it.
- Rename the two crates that are never published as well, so every crate follows `tempering-*`
  or `femto`: `temper-qubo-arrayfire` becomes `tempering-qubo-arrayfire`, and the demo crate
  `temper-bevy` becomes `tempering-bevy`.
- The environment variables `TEMPER_BLESS` and `TEMPER_REPLAY_STRICT` keep their names.

## Consequences

- This supersedes the `temper-core` clause of [0016](0016-annealing-crate-name.md). Earlier
  ADRs are updated to the new names, because no release used the old ones.
