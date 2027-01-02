from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import sim  # noqa: F401
import engine
from sim import brain, loss, worm
from sim.dump import load

ROOT = Path(__file__).resolve().parents[2]
A = brain.Anatomy()
SECONDS = 14.0


def clamped():
    g = engine.genome(str(ROOT / "tests/brain.json"))
    lim = engine.limits()
    return np.clip(g, lim[:, 0] + 0.05, lim[:, 1] - 0.05).astype(np.float32)


def compare(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))), float(np.linalg.norm(a) / np.linalg.norm(b))


@pytest.mark.parametrize("seed", [1, 2, 4])
def test_split_matches_study(seed):
    """Seed 2 has no salt to find, so both slopes of `salt` are nothing."""
    g = clamped()
    life = engine.Life(g, [seed], SECONDS, keep=["curvature", "center"])
    t, f = life.trajectory, life.facts
    terms = {
        "shape": ("curvature", lambda c: loss.shape(c, f["way"], f["span"][0])),
        "salt": ("center", lambda c: loss.salt(c, f["task"], f["salt"], f["start"])),
    }
    score = engine.score(g, [seed], SECONDS)[0]
    print()
    for name, (part, term) in terms.items():
        value, slope = jax.value_and_grad(term)(jnp.asarray(t[part]))
        ours = life.back({part: np.asarray(slope)})
        price = [float(n == name) for n in engine.TERMS]
        rust = engine.study(g, [seed], SECONDS, price)
        want = score[engine.TERMS.index(name)]
        assert abs(float(value) - want) < 1e-5 * max(abs(want), 1.0)
        if not rust.any():
            print(f"seed {seed} {name}: loss {float(value):.6f} Rust {want:.6f}, no slopes")
            assert not ours.any()
            continue
        cos, ratio = compare(ours, rust)
        print(f"seed {seed} {name}: loss {float(value):.6f} Rust {want:.6f}, cosine {cos:.7f}, norm ratio {ratio:.7f}")
        assert cos > 0.99999 and abs(ratio - 1.0) < 1e-4


STEPS = 100
PARTS = [p for p, _ in engine.PARTS]


def test_parts_match_jax():
    """Slopes along every part, from random losses over a short life, next to JAX autodiff of the same loss."""
    d = load("life_test_1")
    dish, heading, noise, schedule = worm.setup_of(d)
    schedule = jax.tree.map(lambda a: a[:, :STEPS], schedule)
    g = load("genes")["test"]
    life = engine.Life(g, [1], STEPS * 0.01, keep=PARTS, chunk=7)
    t = life.trajectory
    assert t["speed"].shape == (16, STEPS)
    rng = np.random.default_rng(0)
    cot = {p: rng.standard_normal(t[p].shape).astype(np.float32) for p in PARTS}
    roll = lambda g: worm.rollout(g, A, dish, heading, noise, schedule, keep=tuple(PARTS))
    pull = jax.jit(lambda g, c: jax.vjp(roll, g)[1](c)[0])
    zero = {p: jnp.zeros_like(c) for p, c in cot.items()}
    print()
    for p in PARTS:
        ours = life.back({p: cot[p]})
        theirs = pull(jnp.asarray(g), {**zero, p: jnp.asarray(cot[p])})
        cos, ratio = compare(ours, theirs)
        print(f"{p:9} cosine {cos:.6f}, norm ratio {ratio:.6f}")
        assert cos > 0.999 and abs(ratio - 1.0) < 0.01, p
    whole = engine.Life(g, [1], STEPS * 0.01, keep=PARTS, chunk=1000)
    assert np.array_equal(life.back(cot), whole.back(cot))
