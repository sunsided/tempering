#!/usr/bin/env bash
# Builds a browser demo into <crate>/www/pkg: the release wasm and its wasm-bindgen glue.
#
#   demos/build-web.sh web-atlas
#   demos/build-web.sh web-bridge
#
# Needs the wasm32-unknown-unknown target and the wasm-bindgen CLI in exactly the version
# of the wasm-bindgen crate pinned in demos/Cargo.toml (`wasm-bindgen = "=X.Y.Z"`):
#   rustup target add wasm32-unknown-unknown
#   cargo install wasm-bindgen-cli --version X.Y.Z --locked
# wasm-opt from binaryen shrinks the output further if it is installed.
# Then serve the page, for example `python3 -m http.server -d demos/web-atlas/www`.
set -euo pipefail

crate="${1:?usage: build-web.sh <web-atlas|web-bridge>}"
workspace="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
out="$workspace/$crate/www/pkg"
library="${crate//-/_}"

cargo build --manifest-path "$workspace/Cargo.toml" -p "$crate" --release \
  --target wasm32-unknown-unknown
wasm-bindgen --target web --no-typescript --out-dir "$out" \
  "$workspace/target/wasm32-unknown-unknown/release/$library.wasm"

if command -v wasm-opt > /dev/null; then
  wasm-opt -Os --enable-bulk-memory --enable-nontrapping-float-to-int \
    -o "$out/${library}_bg.wasm" "$out/${library}_bg.wasm"
fi

ls -l "$out"
