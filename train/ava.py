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
SEEDS = [s for s in range(1, 19) if s % 3 != 2]
AVA = [engine.NEURONS.index(n) for n in ("AVAL", "AVAR")]
AFTER = 100
KEEP = 0.997
SIZE = 0.03
STEPS = 4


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
    scale = engine.scale()
    rng = np.random.default_rng(0)
    # Steps in units of each gene's scale, as `learn` takes them.
    along = lambda d: np.clip(genes + SIZE * scale * d / np.linalg.norm(d), lo, hi).astype(np.float32)
    for k in range(STEPS):
        life, value, slope, steps = run(genes)
        slopes = life.back({"level": slope}, keep=KEEP)
        luck = [run(along(rng.standard_normal(genes.shape)))[1] for _ in range(2)]
        print(f"step {k}: loss {value:.4f} over {steps} worm steps after drops, random steps give {luck[0]:.4f} {luck[1]:.4f}",
              flush=True)
        genes = along(-scale * slopes)
    print(f"after {STEPS} steps: loss {run(genes)[1]:.4f}")
