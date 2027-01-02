# train

The simulator in JAX, so any loss over a life gets slopes from `jax.grad`. And `engine/`, the Rust simulator as a
Python module, so any loss written in Python trains at Rust's speed.

Setup, from the repo root:

    cargo run --release -j 2 --example dump -- train/out
    cd train && CARGO_BUILD_JOBS=2 uv sync

`uv sync` builds `engine/` with maturin, again whenever its Rust or the repo's changes.

Parity and slope tests against Rust:

    .venv/bin/python -m pytest -s

Timing, JAX then Rust, back to back:

    .venv/bin/python speed.py 16 128 1024 --steps 400
    RAYON_NUM_THREADS=2 ../target/release/examples/pace 1024 4
    RAYON_NUM_THREADS=8 .venv/bin/python engine_speed.py 1024 --route engine

## A loss through the engine

Rust lives the life forwards, the loss says how it changes with what the worms did, Rust runs the life backwards:

    life = engine.Life(genes, seeds=[1, 2], seconds=40.0, keep=["level", "center"], neurons=[ava_left, ava_right])
    value, slope = jax.value_and_grad(my_loss)(life.trajectory["level"], life.trajectory["center"])
    genes_slope = life.back({"level": np.asarray(slope[0]), "center": np.asarray(slope[1])}, keep=1.0)

What a loss author has to know:

- Each seed is a batch of 16 dishes from `life::setup`. Worm `16 * seed's place + lane`.
- `engine.PARTS` names what can be kept: `level`, `muscle`, `center`, `head`, `angle`, `curvature`, `speed`,
  `senses`. Each comes as [worms, steps, width], `speed` as [worms, steps]. Step `k` is the worm after `k + 1`
  steps, as in `sim.worm.live`. `neurons` picks columns of `level` by index into `engine.NEURONS`.
- `life.facts` holds what the loss may need but can't change: each step's `drip`, `poke` and `salt_base`, each
  worm's `task`, `salt` and `start`, and `way` and `span` for the windows the score in `life.rs` asks for.
  `events` lists each drop, touch, fade, rise and rain as (worm, step, kind), kinds named in `engine.EVENTS`;
  `repellent` is the drops on the plate each step, [worms, steps, drops, 4], when any dish has them.
- Slopes go back as float32 numpy arrays shaped like the trajectory; `np.asarray` of a JAX array will do.
  Parts left out have no slope. The result is the slope along each gene, summed over worms.
- Taken as given, as in `study`: self contact, hunger, the wall and the touch senses. A worm nearer than 1 mm to
  the wall stops the run.
- Memory: a kept part costs 4 bytes per worm, step and column, twice over once its slopes are in. The way back
  keeps the worms every `chunk` steps, about 7 KB a worm each, and lives each chunk again, about one more
  forward pass. `shape` over 40 s through `curvature` took 1.7 MB a worm in all.
- The engine's threads follow `RAYON_NUM_THREADS`.
- `keep` is the fade of `study`: how much of a slope survives each step back through brain and bends.

`ava.py` is a whole example: AVA should rise in the second after a drop lands on the nose.

## Dishes from outside

`engine.Life.given` lives dishes built in Python instead of `life::setup`: drag, salt blobs, heading and noise
per worm, and per step background salt, drips, touches and the repellent on the plate. `engine_measures.live`
takes what `situations.make` builds, so every kind there runs on the engine, and `engine_measures.take` gives a
measure and its slopes for `life.back`. `grade.py --engine` grades through it.
