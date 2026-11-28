# 0016. The annealing crate is named `tempering`

Status: Accepted; the `temper-core` clause is superseded by [0017](0017-shared-crate-names.md)
Date: 2026-11-28

## Context

After [0015](0015-modules-not-crates.md) the annealing crate, then `temper-san`, became the
flagship crate of the family. Its `-san` suffix only existed to avoid the `sa` abbreviation. The
obvious facade name `temper` is already registered on crates.io by an unrelated project, so it
cannot be used.

## Decision

- Rename `temper-san` to `tempering` (Rust path `tempering::`). The name was free on crates.io
  on 2026-11-28 and refers to the parallel tempering the crate implements.
- Keep `temper-core` as the shared contracts crate. `femto` keeps depending on it.

## Consequences

- The crate has a `tempering` module of its own, so parallel tempering lives at
  `tempering::tempering`. Inside the crate the module is reached as `crate::tempering`, which
  is unambiguous.
- Earlier ADRs are updated to the new name rather than kept as historical text, because no
  release used the old one.
