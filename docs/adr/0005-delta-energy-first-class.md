# 0005. Delta energy is optional but first-class

Status: Accepted
Date: 2026-11-27

## Context

For most combinatorial problems a full energy evaluation is far more expensive than the
change caused by one move: the dungeon example spends 6 to 15 % of a full evaluation on a
delta. Requiring deltas, on the other hand, makes simple problems hard to write.

## Decision

`temper-san` has two problem shapes. `ReversibleProblem::evaluate(&self, mv)` returns an
`Evaluation { delta, work_units }` before the move is applied; `apply` receives that delta.
`TransactionalProblem { begin, commit, rollback }` lets apply-first problems compute the
delta after applying. Every `ReversibleProblem` is a `TransactionalProblem` through a blanket
impl. A full re-evaluation is available as `Annealer::resync`, or every N proposals through
`with_resync_interval`, to clear accumulated rounding error.

## Consequences

- Fast problems pay for deltas only; simple ones implement a full evaluation as the delta.
- The tracked energy can drift from a fresh evaluation in floating point; resync is opt-in.
- `temper-factors` builds deltas from factor incidence, so factor-graph problems get
  delta evaluation without hand-written code.
