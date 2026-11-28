---
title: Demos (Bevy and the browser)
applyTo: "demos/**,.github/workflows/demos.yml"
summary: The demos workspace stays separate, maps tempering::live onto an engine and keeps wasm-bindgen pinned.
---

# Demos

- `demos/` is its own Cargo workspace with its own lockfile and `deny.toml`. No crate of
  the main workspace may depend on Bevy, wasm-bindgen or anything in `demos/`
  ([ADR 0011](../adr/0011-engine-integration-outside-core.md)).
- Engine-neutral logic (sessions, pacing, telemetry) belongs in `tempering::live`; the demo
  crates only map it onto Bevy or a canvas page.
- `wasm-bindgen` is pinned with `=` to the CLI version `build-web.sh` and CI install. Bump
  both together; Dependabot ignores it on purpose.
- `task demos:check` mirrors the `check` job of `demos.yml`; `task demos:smoke` loads both
  pages in headless Chrome like the `web` job. Keep them in sync.
- The `toolkit-*` demos draw with game-toolkit (EUPL-1.2, allowed in `demos/deny.toml`) and
  are native only. game-toolkit links ALSA, udev and D-Bus, so the `check` job installs their
  headers; keep that step while any toolkit demo is a workspace member. Their solver modules
  (`geometry`, `heat`, `traffic`, `gusset`) stay free of game-toolkit and carry the tests.
- `tempering-bevy` is published and released by hand (`docs/release.md`); every other crate
  here stays `publish = false`. Keep its README compatibility table (Bevy, `tempering`) in
  step with its version.
- The demos inherit the project license from `demos/Cargo.toml`, which must match the
  root expression.
