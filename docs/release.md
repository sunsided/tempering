# Releases

Release automation is set up but **switched off**. Nothing is tagged or published until the
repository variable `RELEASE_ENABLED` is set to `true`; both release workflows check it.

Three crates are published: `tempering-core`, `tempering` and `femto`. They set their own
`version` and leave out `publish`; every other member inherits `publish = false` from
`[workspace.package]`. The license is decided ([ADR 0013](adr/0013-license.md),
[ADR 0018](adr/0018-examples-cc0.md)), and the names are free on crates.io
([ADR 0017](adr/0017-shared-crate-names.md)).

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
  Commit subjects decide the bump. In `0.x`, additions and fixes are patch bumps, and a
  subject starting with `Break`, `Change`, `Rename`, `Replace`, `Remove`, `Drop` or `Delete`,
  or a `BREAKING CHANGE:` line, is a minor bump. `cargo-semver-checks` escalates to a breaking
  bump when the API breaks. At 1.0 the regexes in `release-plz.toml` swap to the 1.x pair.
- Merging the release PR tags each released crate as `<crate>-vX.Y.Z` and creates its GitHub
  Release. The tag starts `publish-crates-io.yml`, which re-runs clippy and the tests on the
  tagged commit, then publishes that one crate with crates.io trusted publishing (no stored
  token).
- Releases are opt-in per crate: only the libraries listed in `release-plz.toml` are released.
  Examples are never released. A new library crate is added there explicitly.
- Two release trains: `tempering-core` and `tempering` form the `version_group`
  "tempering" and always release together with one version, because `tempering` re-exports
  the budget and error types of `tempering-core`. `femto` versions on its own.

## Switching releases on

One-time setup, in this order:

1. **GitHub App** for the release bot (tags and PRs made with `GITHUB_TOKEN` would not start
   other workflows). Permissions: Contents read and write, Pull requests read and write. Store
   its client ID as the variable `RELEASE_APP_CLIENT_ID` and its private key as the secret
   `RELEASE_APP_PRIVATE_KEY`. Allow GitHub Actions to create pull requests (Settings,
   Actions, General).
2. **Environment** `crates-io`, restricted to tags matching `*-v*.*.*`.
3. **Names**: check that every crate name to publish is still free on crates.io.
4. **First publish by hand**: trusted publishing needs the crate to exist. Publish once with
   a short-lived token scoped to `publish-new`
   (`cargo publish -p tempering-core -p tempering -p femto`; current cargo orders them itself,
   older cargo needs them one by one in that order), then revoke the token.
5. **Trusted publishing**: for each crate, add a GitHub config on crates.io naming owner
   `sunsided`, repository `tempering`, workflow `publish-crates-io.yml` and environment
   `crates-io`. Renaming the workflow, the environment or the repository breaks this.
6. Set `RELEASE_ENABLED` to `true`.

A failed publish leaves the tag in place, and git-only mode then treats the version as
released. Fix the cause and re-run the failed job; do not delete and recreate the tag.

## tempering-bevy

`tempering-bevy` lives in the `demos/` workspace, which release-plz and
`publish-crates-io.yml` do not cover. It is released by hand, independently of the
`tempering` train:

1. Bump `version` in `demos/tempering-bevy/Cargo.toml` (minor for a new Bevy release or a
   breaking change, patch otherwise) and update the compatibility table of its README.
2. `cargo publish --manifest-path demos/Cargo.toml -p tempering-bevy --dry-run`, then without
   `--dry-run`.
3. Tag the release commit `tempering-bevy-vX.Y.Z` (signed) and push the tag.
   `publish-crates-io.yml` ignores these tags.

Its `tempering` dependency carries a version as well as a path, so a `tempering` release with
breaking changes needs a matching `tempering-bevy` release.

## Checking the configuration locally

```sh
git switch -c tmp/release-check && release-plz update && git diff --stat
git restore . && git switch - && git branch -D tmp/release-check
release-plz release --dry-run
```
