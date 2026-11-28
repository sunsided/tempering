# Contributing to tempering

Thanks for helping out. This file explains how the repository is set up and what a change
needs before it can be merged.

## Setup

1. Install Rust via [rustup](https://rustup.rs/). The toolchain and MSRV are declared in
   `Cargo.toml` (`rust-version`).
2. Install [Task](https://taskfile.dev/installation/). All commands below go through it. Run
   `task` to list them.
3. Optional tools: the tasks tell you when one is missing.
   - [cargo-nextest](https://nexte.st/) for faster tests;
   - [cargo-deny](https://github.com/EmbarkStudios/cargo-deny) and
     [cargo-hack](https://github.com/taiki-e/cargo-hack);
   - [cargo-llvm-cov](https://github.com/taiki-e/cargo-llvm-cov) for coverage;
   - [typos](https://github.com/crate-ci/typos);
   - [mermaid-cli](https://github.com/mermaid-js/mermaid-cli) when changing diagrams;
   - [uv](https://docs.astral.sh/uv/), which runs actionlint and zizmor through `uvx`;
   - nightly Rust plus [cargo-fuzz](https://github.com/rust-fuzz/cargo-fuzz) for fuzzing;
   - `qemu-system-arm` and the `thumbv6m-none-eabi` target for `task check:embedded`;
   - [cargo-kani](https://github.com/model-checking/kani), Miri and
     [cargo-mutants](https://mutants.rs/) for the slower checks in
     [docs/verification.md](https://github.com/sunsided/tempering/blob/main/docs/verification.md).
4. Install the git hooks with [prek](https://prek.j178.dev/) (`prek install`), or with
   `pre-commit install`. Fast checks run on commit; clippy and tests run on push.

## Everyday commands

| Command | What it does |
|---|---|
| `task test` | Tests (nextest if installed) and doctests |
| `task lint` | clippy (pedantic), separator ban, README link check, typos, workflow lints |
| `task fmt` | Format the code |
| `task doc` | Build the docs, private items included, with warnings as errors |
| `task ci` | Everything CI runs. Run it before you open a PR |
| `task bench` | Benchmarks |
| `task fuzz:smoke` | Run every fuzz target briefly (needs nightly) |
| `task build:cross` | Build the libraries for thumbv6m, thumbv7em and wasm32 |
| `task check:embedded` | Check the Cortex-M0 firmware for allocator, fmt, panic and float code, then run it in QEMU |
| `task test:replay` | Replay the recorded traces bit for bit (`TEMPER_BLESS=1` re-records them) |
| `task demos:check` | Format, clippy, docs and tests of the separate `demos/` workspace |
| `task clean` | Remove build output (fuzz corpora and crash artifacts are kept) |

## Code style

- Every item has a doc comment, private items included.
- No `mod.rs`: use `foo.rs` plus `foo/`.
- No `// ----` separator comments. Split the file into modules instead.
- Keep functions small, and extract helpers with descriptive names.
- `clippy::pedantic` must pass. If a lint is wrong in one place, use
  `#[expect(lint, reason = "...")]` on that item. Never `#[allow]`.
- Unsafe code is forbidden: every crate has `#![forbid(unsafe_code)]`.
- The library crates stay `#![no_std]` and allocation-free by default; `alloc` and `std` are
  features. Budgets count work, never time, and a run must not depend on how it is sliced.
  The [ADRs](https://github.com/sunsided/tempering/blob/main/docs/adr/README.md) record why.
- README and doc links use absolute URLs (crates.io renders READMEs outside GitHub).
  Mermaid diagrams are welcome.

Review rules by area are listed in
[docs/review/README.md](https://github.com/sunsided/tempering/blob/main/docs/review/README.md).

## Branches

This repository uses **GitHub Flow**:

- `main` is always releasable.
- Work happens on `feature/<topic>` branches. Bug fixes are feature branches too.
- Open a PR into `main`.

No other prefixes (`fix/`, `chore/`, `deps/`, ...). `task lint:branch`, the pre-push hook and
CI check the branch name. Bot branches (`release/*` from release-plz, `dependabot/*`) are the
only exceptions. Copilot's `copilot/*` branches are renamed to `feature/*` before anyone
works on them.

## Commits and pull requests

- Commit subjects use the **imperative mood**, like Git itself: "Add parser for pair lists",
  "Fix overflow in tile index". Do not write "Added ...", "Adds ..." or `feat: ...`.
- Keep the subject to 72 characters or fewer, capitalized, with no trailing period. Then add
  a blank line and a body that explains *why*. The `commit-msg` hook checks the subject.
- The changelog groups commits by their leading verb (Add, Fix, Remove, Deprecate, ...).
  Write a `BREAKING CHANGE:` line in the body for incompatible changes.
- PRs are merged with a merge commit, or squashed using the PR title and description. Write
  both with care. Head branches are deleted after the merge.
- Keep PRs focused. CI must be green.
- Do not bump versions or edit `CHANGELOG.md` by hand. Releases are automated (see below).

## Releases

Versions follow [Semantic Versioning 2.0](https://semver.org/spec/v2.0.0.html), as Cargo
implements it (in `0.x`, a minor bump is breaking).

Releases are handled by [release-plz](https://release-plz.dev/). Every merge to
`main` updates a release PR. Merging that PR tags the changed crates and creates the
GitHub Releases. Each `<crate>-vX.Y.Z` tag then triggers `publish-crates-io.yml`, which
publishes that crate to crates.io via trusted publishing from the protected `crates-io`
environment. `tempering-core` and `tempering` release together with one version; `femto`
has its own. [docs/release.md](https://github.com/sunsided/tempering/blob/main/docs/release.md)
has the details, including how releases are switched on.

## License

By contributing, you agree that your contributions are licensed under MIT OR Apache-2.0, the
same terms as the project, and that contributions to the examples are dedicated to the public
domain under CC0-1.0. See the License section of the README.
