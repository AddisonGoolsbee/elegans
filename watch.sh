#!/bin/sh
# Shows the newest brains from training at http://localhost:9302
set -e
cd "$(dirname "$0")"
RUSTFLAGS="-C target-feature=+simd128" cargo rustc --release --lib --target wasm32-unknown-unknown --crate-type cdylib
cp target/wasm32-unknown-unknown/release/worm.wasm target/live.wasm
cargo build --release --bin elegans
cp target/release/elegans target/elegans-watch
exec target/elegans-watch watch
