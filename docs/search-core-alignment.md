# Budgets and costs: `temper-core` next to `search-core`

`temper-core` and [`search-core`](https://crates.io/crates/search-core) both let a solver stop
early and continue later. This note compares the two models, records what was aligned, and
lists what is left to decide. It describes `search-core` 0.3.2 and `planning-qubo` 0.2.0.

## The two models

| | `temper-core` | `search-core` |
|---|---|---|
| Budget | `enum Budget { Steps, Evaluations, WorkUnits }`, holding what is **left** | `trait Budget<T> { fn exhausted(&mut self, stats: &T) -> bool }`, a predicate over what was **done** |
| Counters | the fixed struct `Cost { steps, evaluations, work_units }` | the algorithm's own statistics type `T` |
| How it is passed | `&mut Budget`; the solver decrements it and the caller reads the remainder | by value; the counters restart from zero in every start or resume call |
| When it is checked | a unit of work is charged before it is committed and refused if it does not fit | the budget is asked before each unit of work |
| Overdraw | never | by up to one unit of work, if units have different prices |
| Outcome | `Progress { spent: Cost, stop: StopReason }` with `BudgetExhausted`, `Completed`, `Converged` | `Status` with `Finished`, `OutOfBudget` (non-exhaustive) |
| Wall-clock limits | deliberately absent: budgets are counters | possible as a budget adapter in a `std` crate |
| "No limit" | a large number | `Unlimited` |
| Requirements | `no_std`, no allocation, no dependencies | `no_std`, no allocation without the `alloc` feature, no dependencies |

Both agree on what matters for time slicing: limits are deterministic counters, a run takes the
same path however it is sliced, and resuming a finished run does no work.

### Same word, different thing: `Cost`

`search_core::Cost` is a **path cost**: a non-negative, totally ordered scalar that searches add
up along a path and compare (`u32`, `Decimal`, `Lexicographic`, `NonNegF64`).
`temper_core::Cost` is **work done**: three counters that a budget limits. The two never meet
in one signature, but a crate that uses both families has to qualify the name. The counterpart
of `search_core::Cost` on the annealing side is `temper_san::Energy`, not `temper_core::Cost`.

## Where they differ in effect

For limits on steps and evaluations, where every unit of work costs one, both models stop at the
same proposal.

They differ for work units. A proposal's price is only known once its evaluation has run.
`temper-core` charges it before the decision and keeps a proposal that does not fit for the next
call, so `Budget::WorkUnits(n)` never spends more than `n`. A `search-core` predicate sees the
work only afterwards, so a limit of `n` work units stops at the first check at or beyond `n`.

Neither model contains the other:

- A predicate cannot express "never overdraw", and it cannot hand a remainder on to the next
  solver of the same frame.
- An enum over three counters cannot express a deadline, a limit on a solver-specific counter,
  or a combination of limits.

## What was aligned

Nothing in `temper-core` changed shape. The optional feature `search-core` (off by default,
`search-core` without `alloc`) adds the module `temper_core::search`:

| Direction | Conversion |
|---|---|
| `temper` budget used by a search | `impl search_core::Budget<Cost> for temper_core::Budget`: exhausted once the limited counter reaches the limit |
| `search-core` budget used by a `temper` solver | `search::advance_under(budget, unit, \|b\| solver.advance(.., b))`: asks the budget before every `unit` of work (usually `Budget::Steps(1)`), sums the `Progress` |
| Outcome | `impl From<StopReason> for search_core::Status`: `BudgetExhausted` is `OutOfBudget`, the rest is `Finished` |

`advance_under` asks a solver with an empty budget when the outer budget is exhausted. That
costs no work and tells a finished run from a paused one, so resuming a finished run reports
`Finished` whatever the budget says, as the `search-core` conventions ask.

`temper-qubo` is the first user: its samplers implement `planning_qubo::Sampler` with
`Stats = temper_core::Cost`, so the same sampler call takes a closure, `Unlimited`, or
`Budget::Steps(500)`.

## Open decisions

1. **Rename `temper_core::Cost` to `Work`?** It removes the collision with
   `search_core::Cost` and says what the type is. It is a breaking rename across `temper-san`,
   `temper-factors`, the `femto` crates and the examples, and nothing is published yet.
   Recommended, as its own change.
2. **Keep two budget models.** Recommended. The enum is what makes "never overdrawn" and a
   shared per-frame allowance possible on a microcontroller; the predicate is what makes
   deadlines and per-algorithm limits possible. The conversions above cover the crossing in
   both directions without a dependency in the default build.
3. **`Converged` has no `search-core` counterpart.** It maps to `Finished`. If the search crates
   ever need to tell "ran out of work" from "met a tolerance", `Status` is non-exhaustive and
   could gain a variant.
