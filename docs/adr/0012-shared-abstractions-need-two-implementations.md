# 0012. Shared abstractions need evidence from two implementations

Status: Accepted
Date: 2026-11-27

## Context

A shared crate attracts speculative abstractions. Once both families depend on a trait,
changing it is a coordinated breaking change.

## Decision

A concept moves into `temper-core` only after at least two real implementations, ideally one
in each family, need it in the same shape. Until then each family keeps its own version, even
at the cost of some duplication (`femto_core::Scalar` next to `temper_san::Real`, for example).

## Consequences

- `temper-core` stays small: budgets, work counters, progress, errors and workspaces.
- Duplicated concepts are noted and revisited when a second user appears.
