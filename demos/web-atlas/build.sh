#!/usr/bin/env bash
# Builds the browser demo into www/pkg: the release wasm and its wasm-bindgen glue.
#
# Needs the wasm32-unknown-unknown target and the wasm-bindgen CLI in exactly the version
# of the wasm-bindgen crate pinned in demos/Cargo.toml (`wasm-bindgen = "=X.Y.Z"`):
#   rustup target add wasm32-unknown-unknown
#   cargo install wasm-bindgen-cli --version X.Y.Z --locked
# wasm-opt from binaryen shrinks the output further if it is installed.
# Then serve www/, for example with `python3 -m http.server -d demos/web-atlas/www`.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
workspace="$(dirname "$here")"

cargo build --manifest-path "$workspace/Cargo.toml" -p web-atlas --release \
  --target wasm32-unknown-unknown
wasm-bindgen --target web --no-typescript --out-dir "$here/www/pkg" \
  "$workspace/target/wasm32-unknown-unknown/release/web_atlas.wasm"

if command -v wasm-opt > /dev/null; then
  wasm-opt -Os --enable-bulk-memory --enable-nontrapping-float-to-int \
    -o "$here/www/pkg/web_atlas_bg.wasm" "$here/www/pkg/web_atlas_bg.wasm"
fi

ls -l "$here/www/pkg"
