#!/usr/bin/env sh
# Fails when a workspace member does not inherit the license from the root Cargo.toml.
# The license expression is set in one place, `[workspace.package] license`.
set -eu
status=0
for manifest in crates/*/Cargo.toml examples/*/Cargo.toml; do
  [ -e "$manifest" ] || continue
  if ! grep -q '^license.workspace = true$' "$manifest"; then
    echo "$manifest: add \`license.workspace = true\` to [package]"
    status=1
  fi
done
exit "$status"
