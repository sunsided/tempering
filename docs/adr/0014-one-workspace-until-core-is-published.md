# 0014. One workspace until `tempering-core` 0.1 is published

Status: Proposed
Date: 2026-11-27

## Context

Both families depend on `tempering-core`, which is still changing (for example the budget
alignment with `search-core` and the `Cost` to `Work` rename). Splitting the repository now
would turn every core change into a coordinated cross-repository release.

## Decision

Keep all crates in this one workspace until `tempering-core` has a published 0.1 release that
is considered stable. Then move the `femto` family into its own repository, depending on the
published core. At that point decide whether the shared crate should get a neutral name, and
where hybrid demos live (a third examples repository, or dev-only examples here).

## Consequences

- One CI run catches a core change that breaks either family.
- The release configuration (`release-plz.toml`) already tags crates per package
  (`<crate>-vX.Y.Z`), so a later split does not change the tag scheme.
