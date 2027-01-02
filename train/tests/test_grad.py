import jax
import jax.numpy as jnp
import numpy as np
import pytest

import sim  # noqa: F401
from sim import brain, loss, worm
from sim.dump import load

A = brain.Anatomy()
TERMS = ["shape", "straight", "salt", "steer", "back", "joints", "turn", "heed", "quiet", "clean", "speed", "cells"]
SPAN = 200


NAMES = ["shape", "salt", "clean"]


def score(genes, price, dish, heading, noise, schedule, way, task, salt_xy, start, end):
    t = worm.rollout(genes, A, dish, heading, noise, schedule, keep=("center", "curvature", "head"), chunk=100)
    terms = jnp.stack([loss.shape(t["curvature"], way, SPAN), loss.salt(t["center"], task, salt_xy, start),
                       loss.clean(t["head"], schedule["repellent"], task, (SPAN, end))])
    return price @ terms, terms


slopes = jax.jit(jax.value_and_grad(score, has_aux=True), static_argnums=10)


def compare(a, b):
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    return cos, float(np.linalg.norm(a) / np.linalg.norm(b))


@pytest.mark.parametrize("seed", [1, 2, 4])
def test_slopes_match_rust(seed):
    d = load(f"life_test_{seed}")
    assert int(d["span"][0]) == SPAN
    args = (*worm.setup_of(d), jnp.asarray(d["way"]), jnp.asarray(d["task"]), jnp.asarray(d["salt"][:2].T),
            jnp.asarray(d["start"]), int(d["span"][1]))
    genes = jnp.asarray(load("genes")["test"])
    print()
    for k, name in enumerate(NAMES):
        (_, terms), slope = slopes(genes, jnp.eye(len(NAMES))[k], *args)
        want = d["score"][TERMS.index(name)]
        got = float(terms[k])
        rust = d[f"slope_{name}"].sum(axis=1)
        if not rust.any():
            print(f"seed {seed} {name}: JAX {got:.6f} Rust {want:.6f}, nothing asks for it here")
            assert got == want == 0.0 and not np.asarray(slope).any()
            continue
        cos, ratio = compare(np.asarray(slope), rust)
        print(f"seed {seed} {name}: JAX {got:.6f} Rust {want:.6f}, slopes cosine {cos:.4f}, norm ratio JAX/Rust {ratio:.4f}")
        assert abs(got - want) < 1e-3 * max(abs(want), 1e-2)
        assert cos > 0.99 and abs(ratio - 1.0) < 0.01
