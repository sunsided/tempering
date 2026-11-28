# tempering-core

[![crates.io](https://img.shields.io/crates/v/tempering-core.svg)](https://crates.io/crates/tempering-core)
[![docs.rs](https://img.shields.io/docsrs/tempering-core)](https://docs.rs/tempering-core)
[![CI](https://github.com/sunsided/tempering/actions/workflows/ci.yml/badge.svg)](https://github.com/sunsided/tempering/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/sunsided/tempering/graph/badge.svg)](https://codecov.io/gh/sunsided/tempering)
[![MSRV](https://img.shields.io/crates/msrv/tempering-core)](https://crates.io/crates/tempering-core)
[![License](https://img.shields.io/crates/l/tempering-core)](https://github.com/sunsided/tempering#license)
[![unsafe forbidden](https://img.shields.io/badge/unsafe-forbidden-success.svg)](https://github.com/rust-secure-code/safety-dance/)

Shared execution contracts of the [`tempering`](https://crates.io/crates/tempering) and
[`femto`](https://crates.io/crates/femto) solvers: deterministic budgets and work counters,
progress reports, a `Copy` error type and caller-provided scratch memory. `#![no_std]`,
allocation-free and without dependencies by default.

Budgets count deterministic units (steps, evaluations, problem-defined work units), never
wall-clock time. Two runs with the same inputs and the same budget perform the same work on
every target, so a solver can be sliced across game frames or control-loop ticks without
changing its result.

## Usage

```toml
[dependencies]
tempering-core = "0.1"
```

```rust
use tempering_core::{Budget, Work};

let mut budget = Budget::WorkUnits(10);
let step = Work::new(1, 1, 4);

assert!(budget.charge(step).is_ok());
assert!(budget.charge(step).is_ok());
assert!(!budget.can_afford(step));
assert_eq!(budget.remaining(), 2);
```

## Features

| Feature | Enables |
|---|---|
| `gradient` | `gradient`: differentiation contracts, finite-difference checks and a budgeted, resumable L-BFGS with box bounds; pulls in `libm` |
| `search-core` | `search`: a `Budget` as a budget of the [planning-and-search](https://sunsided.github.io/planning-and-search/) crates |
| `serde` | `Serialize` and `Deserialize` for budgets, work counters, progress reports and errors |
| `std` | reserved; enables nothing yet |

## Minimum supported Rust version

Rust 1.85. Raising it is a minor-version change; see
[docs/msrv.md](https://github.com/sunsided/tempering/blob/main/docs/msrv.md).

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/sunsided/tempering/blob/main/LICENSE-APACHE) or
[MIT license](https://github.com/sunsided/tempering/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion
in this work by you, as defined in the Apache-2.0 license, shall be dual licensed as above,
without any additional terms or conditions.

## Contributing

See [CONTRIBUTING.md](https://github.com/sunsided/tempering/blob/main/CONTRIBUTING.md). `tempering-core` is developed in the
[tempering](https://github.com/sunsided/tempering) workspace together with its sibling crates.
