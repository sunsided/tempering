---
title: Rust code
applyTo: "**/*.rs"
summary: House style: docs on every item, no mod.rs, no separators, blank lines, helper extraction, pedantic clippy, no unsafe.
---

# Rust code

- Every module (`//!`), type, field, variant, function, constant and macro has a doc
  comment, private and `pub(crate)` items included. Docs state intent, invariants, units and
  error/panic conditions (`# Errors`, `# Panics`). They do not restate the name.
- No `mod.rs`: modules with children are `foo.rs` plus `foo/`. Integration tests live under
  `tests/it/` (or one directory per feature-gated suite, such as `tests/qubo/`).
- No separator comments (`// -----`, `// =====`). If a file needs sections, split it into
  submodules.
- Leave a blank line after the closing `}` of a block statement when another statement
  follows, and between logical phases of a function.
- One level of abstraction per function. Solver loops are short drivers that call documented
  step functions. If a block needs a "what" comment, extract it into a function named after it.
- `clippy::pedantic` clean (CI runs it with `-D warnings`). Suppression only with a scoped
  `#[expect(lint, reason = "...")]`. Never `#[allow]`, and never crate-level suppression.
- Every crate keeps `#![forbid(unsafe_code)]`.
- The library crates stay `#![no_std]` and allocation-free in their default build. `alloc`
  and `std` are opt-in features ([ADR 0002](../adr/0002-no-std-allocation-free-by-default.md));
  the `cross` job builds them for thumbv6m, thumbv7em and wasm32.
- `tempering` and `femto` depend on `tempering-core`, never on each other
  ([ADR 0001](../adr/0001-separate-annealing-and-fem-crates.md)). A concept moves into
  `tempering-core` only with two real users ([ADR 0012](../adr/0012-shared-abstractions-need-two-implementations.md)).
- Mermaid diagrams in doc comments must match the code they describe. Update them when the
  structure changes.
