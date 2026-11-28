---
title: Documentation
applyTo: "**/*.md,docs/**"
summary: Absolute URLs in published READMEs, valid and current mermaid, doctested code, ADRs never rewritten.
---

# Documentation

- The root README and the crate READMEs (`crates/*/README.md`) are rendered on crates.io
  and docs.rs: every link to a repo file and every image uses an absolute URL
  (`https://github.com/sunsided/tempering/...`). `task lint:readme` checks it. READMEs under
  `docs/`, `demos/` and `examples/` are GitHub-only and may link relatively.
- Crate READMEs are doctested through a `#[cfg(doctest)]` module in each `lib.rs`: their
  Rust blocks must compile and pass. Tag every other block (`toml`, `sh`, `text`). Use
  `rust,ignore` or `rust,no_run` only with a stated reason.
- Mermaid diagrams (```` ```mermaid ````) must render (`task lint:mermaid`) and match the
  code. Flag diagrams that the change makes stale. Keep each under about 15 nodes.
- Keep badges, the License section, the MSRV statement and the feature tables consistent
  with `Cargo.toml` and `docs/msrv.md`.
- ADRs in `docs/adr/` are never rewritten to say something else. A changed decision gets a
  new record, the old record's status links to it, and `docs/adr/README.md` lists both.
- Example READMEs state the expected outcome of the golden run; a change to that outcome
  updates the README in the same commit.
