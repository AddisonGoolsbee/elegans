import os
from pathlib import Path

os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2")

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import grade
import measures as M
import situations as S
from sim import worm
from sim.dump import lanes_first, load

MODEL = Path(__file__).resolve().parents[2] / "models" / "worm.json"
WORMS = 2
MOST = 12


def life_fit(curvature, way):
    """`Fit::add`, `Fit::shape` and `Fit::miss` from life.rs over one window, written out as there."""
    bend, phase = M.WAVES[way]
    W, J = M.WINDOW, M.JOINTS
    total, square, cos, sin = (np.zeros(J) for _ in range(4))
    for k in range(W):
        a = M.TAU * 2.0 * (k % W) / W
        x = curvature[k] / bend
        total += x
        square += x * x
        cos += x * np.cos(a)
        sin += x * np.sin(a)
    X = (cos * np.cos(phase) - sin * np.sin(phase)).sum()
    Y = (cos * np.sin(phase) + sin * np.cos(phase)).sum()
    start = np.arctan2(-Y, X)
    shape = (2.0 * np.hypot(X, Y) - (square.sum() - (total * total).sum() / W)) / M.POWER
    c, s = np.cos(start + phase), np.sin(start + phase)
    miss = 1.0 + (square - total * total / W - 2.0 * (cos * c - sin * s)) / (0.5 * W)
    return shape, miss


@pytest.mark.parametrize("way", [1, -1])
def test_fit_is_lifes(way):
    curvature = lanes_first(load("life_worm_1")["curvature"])[0]
    shape, miss, _ = M.fit({"curvature": jnp.asarray(curvature), "speed": jnp.zeros(len(curvature))}, way)
    for w in (1, 2):
        want_shape, want_miss = life_fit(curvature[w * M.WINDOW : (w + 1) * M.WINDOW], way)
        at = (w + 1) * M.WINDOW - 1 - (M.WINDOW - 1)
        np.testing.assert_allclose(float(shape[at]), want_shape, atol=2e-3)
        np.testing.assert_allclose(np.asarray(miss[at]), want_miss, atol=2e-3)


def test_fit_keys_on_the_way_it_moves():
    curvature = lanes_first(load("life_worm_1")["curvature"])[0]
    t = {"curvature": jnp.asarray(curvature)}
    ahead = M.fit({**t, "speed": jnp.full(len(curvature), 0.2)}, 1)[2]
    back = M.fit({**t, "speed": jnp.full(len(curvature), 0.2)}, -1)[2]
    assert float(ahead.min()) > 1e3 * float(back.max())


def slopes(genes, args, keep, cots):
    """Slopes of the genes for each of a stack of cotangents of the life, from one run forward."""
    life, back = jax.vjp(lambda g: worm.rollout(g, grade.A, *args, keep=keep, chunk=300), genes)
    return jax.vmap(lambda c: back(c)[0])(cots)


slopes = jax.jit(slopes, static_argnums=2)


@pytest.mark.parametrize("name", list(S.KINDS))
def test_every_measure_has_slopes(name):
    genes = jnp.asarray(grade.genes_of(MODEL))
    dish, heading, noise, schedule, info = S.make(name, WORMS, 3, quick=True)
    keep = S.keep(name, quick=True)
    if S.KINDS[name].twin:
        twin = grade.rollout(genes, dish, heading, noise, schedule, keep)
        dish, heading, noise, schedule, info = S.make(name, WORMS, 3, quick=True, twin=twin)
    life = grade.rollout(genes, dish, heading, noise, schedule, keep)
    names = S.KINDS[name].measures
    assert len(names) <= MOST
    cots = []
    for m in names:
        of = lambda t: jax.vmap(lambda t, s: M.MEASURES[m].of(t, s, grade.CELLS))(t, info).mean()
        cots.append(jax.jit(jax.grad(of))(life))
    cots += [jax.tree.map(jnp.zeros_like, life)] * (MOST - len(names))
    got = np.asarray(slopes(genes, (dish, heading, noise, schedule), keep, jax.tree.map(lambda *x: jnp.stack(x), *cots)))
    for m, g in zip(names, got):
        print(f"{name:12} {m:20} largest {np.abs(g).max():.2e}")
        assert np.isfinite(g).all(), m
        assert np.abs(g).max() > 0, m


def test_mutants_have_slopes():
    genes = jnp.asarray(grade.genes_of(MODEL))
    dish, heading, noise, schedule, _ = S.make("bare", WORMS, 3, quick=True)

    def kept(g, gone):
        v = lambda g: jax.vmap(lambda t: M.speed(t, 1000))(worm.rollout(g, grade.A, dish, heading, noise, schedule, chunk=300)).mean()
        return M.kept(v(M.without(grade.A, g, gone)), v(g))

    for label, gone in M.MUTANTS:
        g = np.asarray(jax.jit(jax.grad(lambda g: kept(g, gone)))(genes))
        print(f"{label:12} largest {np.abs(g).max():.2e}")
        assert np.isfinite(g).all() and np.abs(g).max() > 0, label
