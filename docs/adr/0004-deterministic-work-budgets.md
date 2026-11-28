# 0004. Runtime budgets use deterministic work counters first

Status: Accepted
Date: 2026-11-27

## Context

Games need a solver to stop within a frame. Wall-clock limits do that but make results
depend on machine load, so the same seed gives different results on different machines.

## Decision

`tempering_core::Budget` limits exactly one of three deterministic counters of
`tempering_core::Work`: steps, evaluations or problem-defined work units. A solver prices each
indivisible unit of work before doing it and stops before a unit that does not fit; a
budget is never overdrawn. A run is independent of how its budget is sliced: ten calls with
budget 10 give the same result as one call with budget 100. Time-based limits are left to
the caller, who converts measured time into a work budget.

## Consequences

- Results are a function of the inputs, never of timing.
- Under `Budget::WorkUnits` the price of a proposal is known only after it is begun, so the
  annealer may begin, roll back and keep a proposal pending for the next call.
- `tempering-core` can implement `search_core::Budget` (feature `search-core`), so the same
  budget drives Markus's planning-and-search crates.
