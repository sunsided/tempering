# tempering

[![crates.io](https://img.shields.io/crates/v/tempering.svg)](https://crates.io/crates/tempering)
[![docs.rs](https://img.shields.io/docsrs/tempering)](https://docs.rs/tempering)
[![CI](https://github.com/sunsided/tempering/actions/workflows/ci.yml/badge.svg)](https://github.com/sunsided/tempering/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/sunsided/tempering/graph/badge.svg)](https://codecov.io/gh/sunsided/tempering)
[![MSRV](https://img.shields.io/crates/msrv/tempering)](https://crates.io/crates/tempering)
[![License](https://img.shields.io/crates/l/tempering)](https://github.com/sunsided/tempering#license)
[![unsafe forbidden](https://img.shields.io/badge/unsafe-forbidden-success.svg)](https://github.com/rust-secure-code/safety-dance/)

Resumable, budgeted simulated annealing over reversible in-place moves, for game loops,
browsers and microcontrollers. `#![no_std]`, allocation-free, no `unsafe`.

The caller owns one state and the problem describes small moves: the annealer asks for the
energy change of a move on the untouched state, applies only accepted moves and never clones
the problem. A run advances by a budget of steps, evaluations or work units, takes the same
path however it is sliced, and with `i32` or `i64` energies needs no floating-point code at
all. Metropolis-Hastings correction, lexicographic energies, threshold accepting, hill
climbing, adaptive schedules and parallel tempering run on the same kernel.

## Usage

```toml
[dependencies]
tempering = "0.1"
tempering-core = "0.1"
rand_core = "0.10"
```

Sort eight values by swapping adjacent pairs, 64 proposals per frame:

```rust
use rand_core::Rng;
use tempering_core::{Budget, Error, StopReason};
use tempering::{Annealer, Evaluation, Geometric, Proposal, ReversibleProblem, Symmetric};

/// Eight values; the energy counts adjacent pairs that are out of order.
struct Line([u8; 8]);

impl Line {
    /// Returns 1.0 if the pair starting at `left` is out of order, else 0.0.
    fn penalty(&self, left: usize) -> f32 {
        if left + 1 < 8 && self.0[left] > self.0[left + 1] { 1.0 } else { 0.0 }
    }

    /// Sums the penalties of the at most three pairs a swap at `left` touches.
    fn local(&self, left: usize) -> f32 {
        (left.saturating_sub(1)..=left + 1).map(|pair| self.penalty(pair)).sum()
    }
}

impl ReversibleProblem for Line {
    type Move = usize;
    type Undo = usize;
    type Energy = f32;

    fn energy(&self) -> f32 {
        (0..7).map(|pair| self.penalty(pair)).sum()
    }

    fn evaluate(&self, &left: &usize) -> Evaluation<f32> {
        let mut swapped = Line(self.0);
        swapped.0.swap(left, left + 1);

        // Three pairs before and three after: six energy terms visited.
        Evaluation::with_work(swapped.local(left) - self.local(left), 6)
    }

    fn apply(&mut self, &left: &usize, _delta: f32) -> usize {
        self.0.swap(left, left + 1);
        left
    }

    fn undo(&mut self, left: usize) {
        self.0.swap(left, left + 1);
    }
}

/// Picks one of the seven adjacent pairs uniformly.
struct AdjacentSwap;

impl Proposal<Line> for AdjacentSwap {
    fn propose<R: Rng + ?Sized>(&mut self, _: &Line, rng: &mut R) -> usize {
        (rng.next_u32() % 7) as usize
    }
}

# /// A small deterministic generator for the example.
# struct Lcg(u64);
# impl rand_core::TryRng for Lcg {
#     type Error = core::convert::Infallible;
#     fn try_next_u32(&mut self) -> Result<u32, Self::Error> {
#         self.try_next_u64().map(|value| (value >> 32) as u32)
#     }
#     fn try_next_u64(&mut self) -> Result<u64, Self::Error> {
#         self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
#         Ok(self.0)
#     }
#     fn try_fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), Self::Error> {
#         dst.fill(0);
#         Ok(())
#     }
# }
let mut line = Line([5, 3, 8, 1, 7, 2, 6, 4]);
let mut rng = Lcg(42); // any `rand_core::Rng`
let mut proposal = Symmetric(AdjacentSwap);
let mut annealer = Annealer::new(Geometric::new(2.0, 0.99)?, &line)?.with_step_limit(2_000);

// One slice per frame: 64 proposals, never more.
loop {
    let mut frame = Budget::Steps(64);
    let progress = annealer.advance(&mut line, &mut proposal, &mut rng, &mut frame)?;

    if progress.stop == StopReason::Completed {
        break;
    }
}

assert_eq!(annealer.state().step, 2_000);
assert!(annealer.state().best_energy <= 1.0);
# Ok::<(), Error>(())
```

## Features

| Feature | Enables |
|---|---|
| `std` | the threaded executor of parallel tempering, `ParallelTempering::advance_parallel` |
| `serde` | checkpoints of annealers, schedules, parallel-tempering runs, statistics and generators, resumed bit-identically |
| `nalgebra` | anneal a function of a statically sized `nalgebra` vector |
| `qubo` | a sampler for [`planning-qubo`](https://crates.io/crates/planning-qubo) models; needs `alloc` |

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

See [CONTRIBUTING.md](https://github.com/sunsided/tempering/blob/main/CONTRIBUTING.md). `tempering` is developed in the
[tempering](https://github.com/sunsided/tempering) workspace together with its sibling crates.
