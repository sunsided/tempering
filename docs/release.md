# Releases

Release automation is set up but **switched off**. Nothing is tagged or published until both
of these change:

1. the repository variable `RELEASE_ENABLED` is set to `true`, and
2. `publish = false` is removed from `[workspace.package]` in the root `Cargo.toml`.

The license is decided ([ADR 0013](adr/0013-license.md)); the crates are otherwise ready to
be packaged.

## How a release works

```mermaid
flowchart LR
  push[push to main] --> pr[release-plz release-pr<br/>opens or updates a release/* PR]
  pr -->|merge| rel[release-plz release<br/>tags crate-vX.Y.Z and creates GitHub Releases]
  rel -->|tag push| pub[publish-crates-io.yml<br/>verify, then cargo publish]
  pub --> env[(environment crates-io)]
```

- `release-plz.toml` runs release-plz in git-only mode: versions come from git tags, and
  release-plz never runs `cargo publish` itself.
- Every push to `main` updates a release PR that bumps the versions and the changelogs.
  Commit subjects decide the bump: `Add`, `Introduce`, `Support`, `Allow`, `Implement` or
  `Expose` give a minor bump; `cargo-semver-checks` escalates to a breaking bump when the API
  breaks.
- Merging the release PR tags each released crate as `<crate>-vX.Y.Z` and creates its GitHub
  Release. The tag starts `publish-crates-io.yml`, which re-runs clippy and the tests on the
  tagged commit, then publishes that one crate with crates.io trusted publishing (no stored
  token).
- Releases are opt-in per crate: only the libraries listed in `release-plz.toml` are released.
  Examples are never released. A new library crate is added there explicitly.
- All members share the workspace version today, so they are bumped together. Moving to
  per-crate versions (copy the version into each member) is a decision for the first release.

## Switching releases on

One-time setup, in this order:

1. **GitHub App** for the release bot (tags and PRs made with `GITHUB_TOKEN` would not start
   other workflows). Permissions: Contents read and write, Pull requests read and write. Store
   its client ID as the variable `RELEASE_APP_CLIENT_ID` and its private key as the secret
   `RELEASE_APP_PRIVATE_KEY`. Allow GitHub Actions to create pull requests (Settings,
   Actions, General).
2. **Environment** `crates-io`, restricted to tags matching `*-v*.*.*`.
3. **Names**: check that every crate name to publish is still free on crates.io.
4. **First publish by hand**: trusted publishing needs the crate to exist. Remove
   `publish = false`, publish once with a short-lived token scoped to `publish-new`
   (`cargo publish -p temper-core -p temper-san -p temper-factors -p temper-qubo -p femto-core
   -p femto-solve -p femto-dynamics -p femto`; current cargo orders them itself, older cargo
   needs them one by one in that order), then revoke the token.
5. **Trusted publishing**: for each crate, add a GitHub config on crates.io naming owner
   `sunsided`, repository `temper-spike`, workflow `publish-crates-io.yml` and environment
   `crates-io`. Renaming the workflow, the environment or the repository breaks this.
6. Set `RELEASE_ENABLED` to `true`.

A failed publish leaves the tag in place, and git-only mode then treats the version as
released. Fix the cause and re-run the failed job; do not delete and recreate the tag.

## Checking the configuration locally

```sh
git switch -c tmp/release-check && release-plz update && git diff --stat
git restore . && git switch - && git branch -D tmp/release-check
release-plz release --dry-run
```
