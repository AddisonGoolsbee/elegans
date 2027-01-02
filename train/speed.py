"""Worm steps a second in JAX on CPU, forward and forward with slopes, and memory of the reverse pass.

    .venv/bin/python speed.py 16 128 1024 --steps 400
"""
import argparse
import os
import time

import sim  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np

from sim import body, brain, loss, worm
from sim.dump import load

A = brain.Anatomy()


def batch(n, steps):
    """`n` worms on the first dumped setup, each group of 16 with its own noise, nothing dripped or poked."""
    d = load("life_test_1")
    dish, heading, _, _ = worm.setup_of(d)
    reps = n // 16
    tile = lambda a: jnp.concatenate([a] * reps)
    dish = jax.tree.map(tile, dish)
    heading = tile(heading)
    noise = jnp.asarray(np.concatenate([brain.seeds(s) for s in range(reps)]))
    schedule = dict(salt_base=jnp.broadcast_to(dish["salt_base0"][:, None], (n, steps)),
                    drip=jnp.zeros((n, steps, 2)), poke=jnp.zeros((n, steps, 2)),
                    repellent=jnp.zeros((n, steps, 8, 4)))
    return dish, heading, noise, schedule


def timed(f, *args):
    jax.block_until_ready(f(*args))
    t = time.perf_counter()
    jax.block_until_ready(f(*args))
    return time.perf_counter() - t


def run(n, steps, chunk):
    genes = jnp.asarray(load("genes")["test"])
    setup = batch(n, steps)

    def score(g):
        t = worm.rollout(g, A, *setup, keep=("curvature",), chunk=chunk)
        return loss.fit_shape(t["curvature"][:, : steps // loss.WINDOW * loss.WINDOW].reshape(n, -1, loss.WINDOW, 24)).mean()

    forward = jax.jit(lambda g: worm.rollout(g, A, *setup, keep=("curvature",)))
    slopes = jax.jit(jax.grad(score))
    mem = slopes.lower(genes).compile().memory_analysis()
    f, b = timed(forward, genes), timed(slopes, genes)
    return n * steps / f, n * steps / b, mem.temp_size_in_bytes / n


def parts(n, steps):
    """Seconds for `steps` of the brain alone, the body alone, a whole worm, and a scan doing almost nothing."""
    b = brain.compile(A, jnp.asarray(load("genes")["test"]))
    dish, heading, noise, schedule = batch(n, steps)
    ks = jnp.arange(steps)

    def scan(f, carry):
        return jax.jit(jax.vmap(lambda c: jax.lax.scan(lambda c, k: (f(c, k), None), c, ks)[0]))

    mind = jax.vmap(lambda _: brain.mind_start())(heading)
    senses, bend = jnp.zeros(brain.SENSES), jnp.zeros(24)
    brain_only = scan(lambda c, k: brain.mind_step(b, c[0], senses, bend, k, c[1]), (mind, noise))
    bodies = jax.vmap(body.start)(heading)
    pull = 0.3 * jnp.sin(jnp.arange(24.0))
    body_only = jax.jit(jax.vmap(lambda c, d: jax.lax.scan(
        lambda c, k: (body.step(c, pull * jnp.sin(0.02 * k), 0.5 + 0.0 * pull, d["drag"], d["wall"], brain.DT), None),
        c, ks)[0]))
    whole = jax.jit(lambda: worm.rollout(jnp.asarray(load("genes")["test"]), A, dish, heading, noise, schedule,
                                         keep=("speed",)))
    empty = scan(lambda c, k: c * 0.999 + 1e-3, jnp.zeros(n))
    return dict(brain=timed(brain_only, (mind, noise)), body=timed(body_only, bodies, dish), worm=timed(whole),
                scan=timed(empty, jnp.zeros(n)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("sizes", type=int, nargs="+")
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--chunk", type=int, default=100)
    p.add_argument("--parts", action="store_true")
    a = p.parse_args()
    print("load", os.getloadavg(), "XLA_FLAGS", os.environ.get("XLA_FLAGS"))
    if a.parts:
        for n in a.sizes:
            t = parts(n, a.steps)
            print(f"batch {n}, {a.steps} steps: " + ", ".join(f"{k} {v:.2f}s" for k, v in t.items()))
    else:
        print(f"{'batch':>6} {'forward steps/s':>16} {'slopes steps/s':>15} {'reverse MB/worm':>16}")
        for n in a.sizes:
            f, b, m = run(n, a.steps, a.chunk)
            print(f"{n:>6} {f:>16.0f} {b:>15.0f} {m / 1e6:>16.2f}", flush=True)
