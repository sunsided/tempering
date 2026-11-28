#!/usr/bin/env sh
# Fails when a workspace member does not inherit the license from the root Cargo.toml.
# The license expression is set in `[workspace.package] license`, once in the root Cargo.toml
# and once, with the same value, in demos/Cargo.toml.
set -eu
status=0
for manifest in crates/*/Cargo.toml examples/*/Cargo.toml demos/*/Cargo.toml; do
  [ -e "$manifest" ] || continue
  if ! grep -q '^license.workspace = true$' "$manifest"; then
    echo "$manifest: add \`license.workspace = true\` to [package]"
    status=1
  fi
done
exit "$status"
