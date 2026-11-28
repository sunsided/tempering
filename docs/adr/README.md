# Architecture decision records

Each record states one decision, why it was made and what follows from it. Records 0001 to
0012 are the set proposed in the project's research report; they describe the code as it is
built, with pointers into it. Later records cover decisions taken while building.

A record is never rewritten to say something else. A changed decision gets a new record that
supersedes the old one, and the old one's status links to it.

| No. | Decision | Status |
|---|---|---|
| [0001](0001-separate-annealing-and-fem-crates.md) | Annealing and FEM stay separate crates | Accepted |
| [0002](0002-no-std-allocation-free-by-default.md) | Core is `no_std` and allocation-free by default | Accepted |
| [0003](0003-caller-owns-state.md) | The caller owns the state | Accepted |
| [0004](0004-deterministic-work-budgets.md) | Runtime budgets use deterministic work counters first | Accepted |
| [0005](0005-delta-energy-first-class.md) | Delta energy is optional but first-class | Accepted |
| [0006](0006-hastings-correction.md) | Asymmetric proposals require a Hastings correction | Accepted |
| [0007](0007-assembled-and-matrix-free-operators.md) | FEM supports assembled and matrix-free operators equally | Accepted |
| [0008](0008-no-mesh-container-in-core.md) | Core owns no mesh container | Accepted |
| [0009](0009-internal-dense-kernels-external-adapters.md) | Small dense kernels are internal; external math crates are adapters | Accepted |
| [0010](0010-tiered-determinism.md) | Determinism guarantees are tiered and documented | Accepted |
| [0011](0011-engine-integration-outside-core.md) | Bevy, WGPU and WASM integration never enter core crates | Accepted |
| [0012](0012-shared-abstractions-need-two-implementations.md) | Shared abstractions need evidence from two implementations | Accepted |
| [0013](0013-license.md) | License: MIT OR Apache-2.0 | Accepted, partly superseded by [0018](0018-examples-cc0.md) |
| [0014](0014-one-workspace-until-core-is-published.md) | One workspace until `tempering-core` 0.1 is published | Proposed |
| [0015](0015-modules-not-crates.md) | Three library crates; modules for subsystems, features for dependencies | Accepted |
| [0016](0016-annealing-crate-name.md) | The annealing crate is named `tempering` | Accepted, partly superseded by [0017](0017-shared-crate-names.md) |
| [0017](0017-shared-crate-names.md) | The shared contracts crate is named `tempering-core` | Accepted |
| [0018](0018-examples-cc0.md) | Examples are public domain (CC0-1.0) | Accepted |

## Template

```markdown
# NNNN. Title in imperative or declarative form

Status: Proposed | Accepted | Superseded by [NNNN](NNNN-...md)
Date: YYYY-MM-DD

## Context
## Decision
## Consequences
```
