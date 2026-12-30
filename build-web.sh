#!/bin/sh
# usage: build-web.sh models/worm.json
set -e
cd "$(dirname "$0")"
RUSTFLAGS="-C target-feature=+simd128" cargo rustc --release --lib --target wasm32-unknown-unknown --crate-type cdylib
cp target/wasm32-unknown-unknown/release/worm.wasm docs/worm.wasm
cargo run --release --bin elegans -- publish "$1"
./stamp.sh
