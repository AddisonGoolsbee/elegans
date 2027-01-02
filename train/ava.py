"""A loss Rust never had: AVA should rise in the second after a drop lands on the nose. Slopes by the engine,
then a step down them.

    .venv/bin/python ava.py
"""
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import sim  # noqa: F401
import engine

ROOT = Path(__file__).resolve().parent.parent
SECONDS = 40.0
SEEDS = [1, 2, 4, 5]
AVA = [engine.NEURONS.index(n) for n in ("AVAL", "AVAR")]
AFTER = 100


def after_drops(drip):
    """1 in the second after a drop lands on the nose, [worms, steps]."""
    on = drip[:, :, 0] > 0
    lands = on & ~np.pad(on, ((0, 0), (1, 0)))[:, :-1]
    seen = np.cumsum(lands, 1)
    return seen - np.pad(seen, ((0, 0), (AFTER, 0)))[:, :-AFTER] > 0


def loss(level, after):
    return -(level.mean(-1) * after).sum() / after.sum()


def run(genes):
    life = engine.Life(genes, SEEDS, SECONDS, keep=["level"], neurons=AVA)
    after = jnp.asarray(after_drops(life.facts["drip"]), jnp.float32)
    value, slope = jax.value_and_grad(loss)(jnp.asarray(life.trajectory["level"]), after)
    return life, float(value), np.asarray(slope), int(after.sum())


if __name__ == "__main__":
    genes = engine.genome(str(ROOT / "models/worm.json"))
    lo, hi = engine.limits().T
    life, before, slope, steps = run(genes)
    slopes = life.back({"level": slope})
    print(f"{steps} worm steps after drops, loss {before:.5f}, slope norm {np.linalg.norm(slopes):.4g}")
    for size in [0.01, 0.03, 0.1, 0.3]:
        step = -size * slopes / np.linalg.norm(slopes)
        moved = np.clip(genes + step, lo, hi).astype(np.float32)
        now = run(moved)[1]
        print(f"step {size}: loss {before:.5f} -> {now:.5f}, slopes said {before + float(slopes @ (moved - genes)):.5f}")
