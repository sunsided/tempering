# 0013. License: MIT OR Apache-2.0

Status: Accepted; the examples clause is superseded by [0018](0018-examples-cc0.md)
Date: 2026-11-27

## Context

The crates could not be published while the license was open. The candidates were
"EUPL-1.2 OR MPL-2.0" (file-level copyleft) and the Rust ecosystem convention
"MIT OR Apache-2.0".

## Decision

Markus chose "MIT OR Apache-2.0" for all temper and femto crates, examples included. The
expression is set once, in `[workspace.package] license` of the root `Cargo.toml`; every
member inherits it with `license.workspace = true`, which CI checks
(`scripts/check-license-inheritance.sh`). The texts are in `LICENSES/` (linked into each
crate directory so `cargo package` ships them), with root copies `LICENSE-MIT` and
`LICENSE-APACHE` for GitHub's license detection. `REUSE.toml` states the same expression.

## Consequences

- The crates can be published once Markus asks; `publish = false` stays until then.
- Changing the license later needs the consent of every contributor.
