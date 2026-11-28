---
title: CI, Taskfile and hooks
applyTo: ".github/workflows/**,Taskfile.dist.yaml,**/Taskfile.dist.yaml,.pre-commit-config.yaml,scripts/**"
summary: Keep task ci, ci.yml and hooks in sync; pinned, least-privilege workflows.
---

# CI, Taskfile and hooks stay in sync

- The `ci` task in `Taskfile.dist.yaml` mirrors the jobs in `.github/workflows/ci.yml`
  (`branch`, `fmt`, `clippy`, `style`, `doc`, `test`, `cross`, `embedded`, `msrv`, `deny`,
  `fuzz`). A change that adds, removes or renames a job, or changes its
  flags, makes the same change to `task ci` and the task it calls, and the other way round.
- CI-only by design, with no `task ci` mirror: the `coverage` job (`task coverage` runs it
  locally) and the `arrayfire` job in `ci.yml`, all of `security.yml`, `replay.yml`, `nightly.yml`, `demos.yml` (mirrored by
  `task demos:check`), `release-plz.yml` and `publish-crates-io.yml`.
- nextest cannot list `harness = false` test binaries. The `no_alloc` test of
  `rectangle-packing` is excluded with `-E 'not binary(no_alloc)'` and run by `cargo test`;
  a new `harness = false` test needs the same treatment in `test`, `coverage` and CI.
- Local hooks in `.pre-commit-config.yaml` call Taskfile tasks. They must not duplicate
  commands.
- Every `uses:` is pinned to a full 40-character commit SHA, with a `# vX.Y.Z` comment.
  `dtolnay/rust-toolchain` stays on `@master` with an explicit `toolchain:`. Reject tag or
  branch refs.
- Workflows set `permissions: {}` at the top, and each job the least privilege it needs.
  Every `actions/checkout` sets `persist-credentials: false`.
- No `pull_request_target`. No `${{ github.event.* }}` or other untrusted expressions
  directly in `run:`; pass them through `env:`.
- Do not rename `publish-crates-io.yml` or its `crates-io` environment: crates.io trusted
  publishing is bound to both. Releases stay gated on the `RELEASE_ENABLED` variable.
- `scripts/check-branch.sh` is the single definition of allowed branch names, used by the
  Taskfile, the hook and the CI `branch` job.
- Taskfile commands containing `: ` (for example `--skip moves::`) are quoted, or YAML
  reads them as mappings and the whole Taskfile stops parsing.
- New jobs that should gate merges must also be added to the ruleset. Mention that in the PR.
