#!/usr/bin/env sh
# Fails when a workspace member declares the wrong license.
# Library crates and demos inherit the project expression, set in `[workspace.package] license`
# once in the root Cargo.toml and once, with the same value, in demos/Cargo.toml. The examples
# are CC0-1.0 (ADR 0018), matching the override in REUSE.toml.
set -eu
status=0
for manifest in crates/*/Cargo.toml demos/*/Cargo.toml; do
  [ -e "$manifest" ] || continue
  if ! grep -q '^license.workspace = true$' "$manifest"; then
    echo "$manifest: add \`license.workspace = true\` to [package]"
    status=1
  fi
done
for manifest in examples/*/Cargo.toml; do
  [ -e "$manifest" ] || continue
  if ! grep -q '^license = "CC0-1.0"$' "$manifest"; then
    echo "$manifest: examples are public domain; set \`license = \"CC0-1.0\"\` in [package]"
    status=1
  fi
done
exit "$status"
