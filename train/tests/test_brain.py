import jax
import jax.numpy as jnp
import numpy as np

import sim  # noqa: F401
from sim import brain
from sim.dump import lanes_first, load

A = brain.Anatomy()


def test_genome_layout():
    assert A.len == load("genes")["worm"].size == 3492


def test_noise_is_rusts():
    d = load("brain")
    state = jnp.asarray(brain.seeds(7))
    got = []
    for _ in range(3):
        u, state = jax.vmap(brain.draws)(state)
        got.append(u)
    np.testing.assert_array_equal(np.concatenate(got, axis=1).T, d["draws"])


def run_brain(genes, senses, curvature):
    b = brain.compile(A, jnp.asarray(genes))

    def one(senses, curvature, noise):
        def step(carry, x):
            m, noise = carry
            k, s, c = x
            m, noise = brain.mind_step(b, m, s, c, k, noise)
            return (m, noise), m

        ks = jnp.arange(senses.shape[0])
        return jax.lax.scan(step, (brain.mind_start(), noise), (ks, senses, curvature))[1]

    return jax.jit(jax.vmap(one))(senses, curvature, jnp.asarray(brain.seeds(7)))


def test_brain_steps_match():
    d = load("brain")
    got = run_brain(load("genes")["worm"], lanes_first(d["senses"]), lanes_first(d["curvature"]))
    for key in ["level", "muscle", "chemical", "organ", "tired"]:
        want = lanes_first(d[key])
        err = np.abs(np.asarray(got[key]) - want).max(axis=(0, 2))
        print(key, " ".join(f"{k}:{err[k]:.1e}" for k in [0, 9, 99, 299]))
        assert err[:100].max() < 1e-4, key
