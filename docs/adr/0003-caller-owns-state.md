# 0003. The caller owns the state

Status: Accepted
Date: 2026-11-27

## Context

An engine that owns the problem state forces a copy into and out of it, hides the state
behind accessors and fights the caller's own data layout, for example an ECS world. It also
makes resuming a run across frames awkward.

## Decision

Solvers hold only their own bookkeeping. The problem, the proposal generator, the random
number generator and the budget are passed by `&mut` on every call, for example
`Annealer::advance(&mut problem, &mut proposal, &mut rng, &mut budget)` and
`ConjugateGradient::advance(operator, preconditioner, rhs, x, workspace, budget)`.
Best-state tracking is explicit: `EnergyOnly` keeps no copy, `Checkpoint<T>` copies into
storage the caller supplies. Parallel tempering takes a caller-owned `[P; N]`.

## Consequences

- No hidden clone of the state ever happens; the caller decides what a snapshot costs.
- A run can be paused and resumed between any two calls, and resumes bit-identically.
- Checkpointing a run means persisting the caller's state plus the solver's bookkeeping,
  which is what the optional `serde` feature serializes.
