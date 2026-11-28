---
title: Crates and releases
applyTo: "**/Cargo.toml,release-plz.toml,.github/workflows/release-plz.yml,.github/workflows/publish-crates-io.yml,**/CHANGELOG.md,deny.toml"
summary: Crate metadata, version groups, deny policy, release-plz and trusted publishing.
---

# Crates and releases

- Versions are SemVer 2.0. Pre-releases (`-rc.1`) are fine, build metadata (`+...`) is not.
- Versions and `CHANGELOG.md` are managed by release-plz release PRs. Do not bump versions
  or edit generated changelog entries by hand in feature PRs.
- Published crates: `tempering-core` and `tempering` (one version group) and `femto` (its own
  version). Every other crate (`tempering-qubo-arrayfire`, examples, demos, fuzz) has
  `publish = false` and `release = false` in `release-plz.toml`.
- Every published crate has `description`, `license`, `repository`, `readme`, `keywords`
  (at most 5), `categories` (valid crates.io slugs), `rust-version` and
  `package.metadata.docs.rs`, and packages `LICENSES/` and `docs/mermaid.html`
  (`cargo package --list`).
- Library crates and demos inherit `license.workspace = true`; example crates declare
  `license = "CC0-1.0"`. `task lint:license` checks both.
- Path dependencies of published crates carry a `version`, in `[workspace.dependencies]`.
- New dependencies must pass `cargo deny check`: allowed licenses, no advisories, no git or
  unknown-registry sources. They must not break `no_std` in the default build.
- Raising `rust-version` follows [docs/msrv.md](../msrv.md): a minor release, a changelog
  note, never a patch release.
- release-plz runs in git-only mode: it tags `<crate>-vX.Y.Z` and creates GitHub Releases.
  `publish-crates-io.yml` publishes from the tag in the `crates-io` environment via trusted
  publishing (`id-token: write`, no `CARGO_REGISTRY_TOKEN`). Keep it that way.
- Changelog groups and bumps come from imperative subject verbs (`release-plz.toml`). In
  0.x, additions are patch and breaking changes minor. A subject that hides a feature behind
  "Update ..." lands under Changed; flag it.
