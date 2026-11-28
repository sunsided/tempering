# 0001. Annealing and FEM stay separate crates

Status: Accepted
Date: 2026-11-27

## Context

The project combines a simulated-annealing engine and a small finite-element stack. Users of
one rarely need the other: a level generator does not want a sparse solver in its dependency
tree, and a soft-body simulation does not want proposal and schedule traits. A single crate
would also couple their release cycles and their compile times.

## Decision

The annealing family (`tempering`, `temper-factors`, `temper-qubo`) and the FEM family
(`femto`, `femto-core`, `femto-solve`, `femto-dynamics`) are separate crates. Neither family
depends on the other. Both depend only on the small shared `tempering-core` (budgets, work
counters, errors, workspaces). Code that uses both, such as the SA-plus-FEM bridge demo,
lives at application level, in an example.

## Consequences

- Each family can be used, versioned and eventually moved to its own repository alone
  ([0014](0014-one-workspace-until-core-is-published.md)).
- Anything both families need has to earn its place in `tempering-core`
  ([0012](0012-shared-abstractions-need-two-implementations.md)).
- Hybrid code cannot reach into either family's internals; it uses the public API only, which
  keeps that API honest.
