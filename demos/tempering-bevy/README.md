# tempering-bevy

[![crates.io](https://img.shields.io/crates/v/tempering-bevy.svg)](https://crates.io/crates/tempering-bevy)
[![docs.rs](https://img.shields.io/docsrs/tempering-bevy)](https://docs.rs/tempering-bevy)
[![Demos](https://github.com/sunsided/tempering/actions/workflows/demos.yml/badge.svg)](https://github.com/sunsided/tempering/actions/workflows/demos.yml)
[![MSRV](https://img.shields.io/crates/msrv/tempering-bevy)](https://crates.io/crates/tempering-bevy)
[![License](https://img.shields.io/crates/l/tempering-bevy)](https://github.com/sunsided/tempering#license)
[![unsafe forbidden](https://img.shields.io/badge/unsafe-forbidden-success.svg)](https://github.com/rust-secure-code/safety-dance/)

A [Bevy](https://bevy.org) plugin that advances [`tempering`](https://crates.io/crates/tempering)
and [`femto`](https://crates.io/crates/femto) solvers by a work budget per frame.

Those solvers never run to completion in one call: they advance by a deterministic budget and
resume exactly where they stopped. That fits a game loop, where each frame can afford a few
milliseconds of optimization or simulation. Everything engine-neutral (sessions, telemetry,
pacing) lives in [`tempering::live`](https://docs.rs/tempering/latest/tempering/live/); this
crate maps it onto entities:

- `Solver<S>`: a component holding a `Session`, such as an annealing run or a FEM solve.
- `SolverBudget`: what the solver may spend per frame, a fixed `Budget` or a `Pacer` that
  follows a target time per frame.
- `SolverStatus`: the HUD figures, updated every frame.
- `Paused`: a marker that skips the solver until it is removed.
- `SolverFinished` and `SolverFailed`: messages written once when a run completes or fails.
- `TemperPlugin<S>`: advances every `Solver<S>` once per frame in the `Update` schedule.

It depends on `bevy_app`, `bevy_ecs` and `bevy_platform` only, not on the rendering stack.

## Usage

```toml
[dependencies]
tempering-bevy = "0.1"
tempering = "0.1"
```

```rust
use bevy_app::App;
use tempering_bevy::{Solver, SolverBudget, SolverStatus, TemperPlugin};
use tempering::live::{Budget, Error, Progress, Session, StopReason, Telemetry, Work};

/// A countdown that finishes after ten steps.
struct Countdown(u64);

impl Session for Countdown {
    fn advance(&mut self, budget: &mut Budget) -> Result<Progress, Error> {
        let steps = budget.remaining().min(self.0);
        self.0 -= steps;
        *budget = Budget::Steps(0);

        let stop = if self.0 == 0 { StopReason::Completed } else { StopReason::BudgetExhausted };
        Ok(Progress::new(Work::new(steps as u32, 0, steps), stop))
    }

    fn telemetry(&self) -> Telemetry {
        Telemetry { step: 10 - self.0, complete: self.0 == 0, ..Telemetry::default() }
    }
}

let mut app = App::new();
app.add_plugins(TemperPlugin::<Countdown>::default());

let solver = app
    .world_mut()
    .spawn((Solver(Countdown(10)), SolverBudget::Fixed(Budget::Steps(4))))
    .id();

for _ in 0..3 {
    app.update();
}

let status = app.world().get::<SolverStatus>(solver).unwrap();
assert!(status.telemetry.complete);
assert_eq!(status.frames, 3);
```

The [demos](https://github.com/sunsided/tempering/tree/main/demos) use it for a texture atlas
packed live and a truss bridge designed live: `bevy-atlas` and `bevy-bridge`.

## Compatibility

| `tempering-bevy` | Bevy | `tempering` |
|---|---|---|
| 0.1 | 0.20 | 0.1 |

A new Bevy release with breaking changes means a new minor release of this crate.

## Minimum supported Rust version

Rust 1.97.1, the one of Bevy 0.20. It follows Bevy's, and is higher than the 1.85 of the
`tempering` crates.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/sunsided/tempering/blob/main/LICENSE-APACHE) or
[MIT license](https://github.com/sunsided/tempering/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion
in this work by you, as defined in the Apache-2.0 license, shall be dual licensed as above,
without any additional terms or conditions.

## Contributing

See [CONTRIBUTING.md](https://github.com/sunsided/tempering/blob/main/CONTRIBUTING.md).
`tempering-bevy` is developed in the `demos/` workspace of
[tempering](https://github.com/sunsided/tempering), apart from the `no_std` crates, so that
Bevy never enters their build.
