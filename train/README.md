# train

The simulator in JAX, so any loss over a life gets slopes from `jax.grad`.

Setup, from the repo root:

    cargo run --release -j 2 --example dump -- train/out
    cd train && uv sync

Parity and slope tests against Rust:

    .venv/bin/python -m pytest -s

Timing, JAX then Rust, back to back:

    .venv/bin/python speed.py 16 128 1024 --steps 400
    RAYON_NUM_THREADS=2 ../target/release/examples/pace 1024 4
