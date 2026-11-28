---
title: Determinism, budgets and replay
applyTo: "crates/tempering/src/**,crates/tempering-core/src/**,crates/femto/src/solve/**,crates/femto/src/dynamics/**,crates/tempering/tests/**,crates/tempering/tests/fixtures/**"
summary: Budgets are never overdrawn, runs are slicing-invariant, traces replay bit for bit.
---

# Determinism, budgets and replay

- A budgeted call never spends more than its `Budget` allows, and a proposal that does not
  fit is kept for the next call. Any change to how work is priced or charged needs a test
  that a run is identical however it is sliced into budgets.
- Budgets count deterministic `Work` (steps, evaluations, work units), never time
  ([ADR 0004](../adr/0004-deterministic-work-budgets.md)). Reject wall-clock limits in the
  library crates.
- All randomness comes from the caller's `rand_core` generator. No global or thread-local
  RNG, no `HashMap` iteration order, no address-dependent behaviour.
- Transcendentals come from `libm`, never from `std` or the platform C library. No
  `mul_add`, no target-specific intrinsics in the float path
  ([determinism](../determinism.md)).
- A change that alters a golden seed, a digest or a replay fixture
  (`crates/tempering/tests/fixtures/*.trace`, regenerated with `TEMPER_BLESS=1`) names the
  change in the PR and says why the old path was wrong. Silent re-blessing hides regressions.
- `undo` restores the exact previous state, and `evaluate` matches a full re-evaluation;
  the `contract` helpers (`delta_residual`, `undo_restores`, `rollback_restores`) are the
  check. New problems in tests or examples use them.
- Integer energies keep the acceptance path free of floating point; the `embedded` job's
  firmware check fails if a float routine links.
