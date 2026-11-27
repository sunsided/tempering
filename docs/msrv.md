# Minimum supported Rust version

The minimum supported Rust version (MSRV) of every library crate in this workspace is set
once, as `rust-version` in `[workspace.package]` of the root `Cargo.toml`. It is currently
**1.85** (edition 2024 needs at least that).

## Contract

- The MSRV is verified, not aspirational: the `msrv` job in `.github/workflows/ci.yml`
  (and `task msrv` locally) runs `cargo check --workspace --all-features` with exactly that
  toolchain on every pull request.
- It covers the library targets with all features. Tests, benches, examples and
  dev-dependencies may need a newer compiler.
- Patch releases never raise the MSRV.
- Raising it is allowed in a minor release (in `0.x`: a release that bumps the minor
  number), is named in the changelog, and goes with a reason: a language or library feature
  that the code uses, or a dependency that needs it.
- The target is not "as low as possible". A new MSRV may be any stable release at least
  two releases behind the current stable one (stable minus two), which is roughly a
  three-month window for users to catch up.

## Integration crates

Crates that integrate a fast-moving dependency (an engine such as Bevy, or an adapter whose
upstream raises its own MSRV often) may set a higher `rust-version` of their own: a literal
value in their `[package]` instead of `rust-version.workspace = true`. They say so in their
README, and the `msrv` job leaves them out with `--exclude`. Such a crate never raises the MSRV of the core crates
([ADR 0011](adr/0011-engine-integration-outside-core.md)).

## Examples

An example that integrates a crate with a higher MSRV sets its own `rust-version` and is left
out of the MSRV check (`--exclude` in the `msrv` job and task): `uncertain-loads`
(polyzonotope, 1.89) and `width-vs-annealing` (width-search, 1.86). Examples are never
released, so this does not touch the contract above.

## Raising the MSRV

1. Change `rust-version` in the root `Cargo.toml`, and nothing else in the same commit.
2. Update the number in this file and in the README.
3. Name the reason in the commit body; release-plz carries it into the changelog.
