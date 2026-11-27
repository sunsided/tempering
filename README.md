# temper-spike

A spike for budgeted, allocation-free simulated annealing in Rust, built to run the same way
in a game loop, in a browser and on a microcontroller.

`temper` is a working name.

## What is different

Most annealing crates ask for a new candidate state per iteration and evaluate it from
scratch. Here the caller owns one state and the problem describes small reversible moves:

- **Incremental.** The engine asks for the energy change of a move on the untouched state.
  A rejected proposal costs one delta evaluation and no mutation. The problem type is never
  cloned.
- **Budgeted.** `advance` runs as many proposals as a budget of steps, evaluations or
  problem-defined work units allows. A budget is never overdrawn.
- **Resumable and reproducible.** A run takes the same path no matter how it is sliced into
  budgets. All randomness comes from the `rand_core` generator the caller passes in.
- **Correct for asymmetric proposals.** Acceptance uses the Metropolis-Hastings ratio,
  evaluated in the log domain.
- **Small.** `#![no_std]`, no allocator, no `unsafe`. Dependencies: `rand_core` and `libm`.

## Crates

| Crate | Contents |
|---|---|
| [`temper-core`](https://github.com/sunsided/temper-spike/tree/main/crates/temper-core) | `Budget`, `Cost`, `Progress`, `StopReason`, the static `Error` enum, scratch-memory contracts |
| [`temper-sa`](https://github.com/sunsided/temper-spike/tree/main/crates/temper-sa) | `ReversibleProblem`, `Proposal`, `HastingsProposal`, cooling schedules, the resumable `Annealer`, best-state tracking |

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

The crate documentation of `temper-sa` has a complete, compiling example.

## Determinism

Decisions are a function of the initial state, the schedule, the proposal and the random
number generator. Logarithms come from the pure-Rust `libm` on every target. Bit-identical
runs across targets additionally need a generator with a portable output stream and energies
whose arithmetic is exact, such as integer-valued floats.

## Development

```sh
cargo test --workspace
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo build --workspace --target thumbv6m-none-eabi
cargo build --workspace --target wasm32-unknown-unknown
```

With [Task](https://taskfile.dev) installed, `task ci` runs everything CI runs.

The minimum supported Rust version is 1.85.

## License

Not chosen yet. The crates are marked `publish = false` until it is.
