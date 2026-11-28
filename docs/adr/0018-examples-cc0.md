# 0018. Examples are public domain (CC0-1.0)

Status: Accepted
Date: 2026-11-28

## Context

[0013](0013-license.md) put the examples under the project license, "MIT OR Apache-2.0".
The examples exist to be copied: a reader who builds on one has to carry the license notice
along, which is friction for a few dozen lines of glue code.

## Decision

- The code under `examples/` and under each crate's `examples/` directory is dedicated to the
  public domain under CC0-1.0. Everything else keeps "MIT OR Apache-2.0".
- `REUSE.toml` states this with an override annotation. The example crates under `examples/`
  declare `license = "CC0-1.0"` in their manifests; `scripts/check-license-inheritance.sh`
  checks both kinds of manifest. `LICENSES/CC0-1.0.txt` holds the text.
- A crate's own `examples/` directory ships inside that crate, whose Cargo `license` stays the
  project expression; the per-file REUSE annotation is what marks those files CC0-1.0.

## Consequences

- This supersedes the "examples included" part of [0013](0013-license.md).
- `deny.toml` already allows CC0-1.0, so cargo-deny accepts the example crates.
