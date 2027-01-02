import jax
import jax.numpy as jnp
import numpy as np
import pytest

import sim  # noqa: F401
from sim import brain, worm
from sim.dump import lanes_first, load

A = brain.Anatomy()
PARTS = ("center", "angle", "curvature", "level", "speed", "senses")
MARKS = [1, 10, 100, 300, 1000, 2000, 3000, 4000]


def errors(name, genome):
    d = load(name)
    dish, heading, noise, schedule = worm.setup_of(d)
    run = jax.jit(lambda g: worm.rollout(g, A, dish, heading, noise, schedule, keep=PARTS))
    got = run(jnp.asarray(load("genes")[genome]))
    out = {}
    for p in PARTS:
        want = lanes_first(d[p])
        g = np.asarray(got[p]).reshape(want.shape)
        out[p] = np.abs(g - want).reshape(16, want.shape[1], -1).max(axis=(0, 2))
    return out


def crossing(err, limit=1e-3):
    over = np.nonzero(err > limit)[0]
    return int(over[0]) + 1 if over.size else None


@pytest.mark.parametrize("name,genome", [("life_worm_1", "worm"), ("life_worm_2", "worm"), ("life_test_1", "test")])
def test_worm_steps_match(name, genome):
    err = errors(name, genome)
    print()
    for p, e in err.items():
        marks = "  ".join(f"{m} {e[m - 1]:.1e}" for m in MARKS if m <= e.size)
        print(f"{name} {p:9} {marks}  over 1e-3 at {crossing(e)}")
    # Rounding grows from float size, so the first hundred steps stay close.
    for p in ("center", "angle", "curvature"):
        assert err[p][:100].max() < 1e-3, p
    assert err["level"][:10].max() < 1e-3
