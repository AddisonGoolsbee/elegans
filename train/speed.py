"""Worm steps a second in JAX on CPU, forward or with slopes, and CPU microseconds per worm step. Each size runs in its own process so peak memory is
its own.

    .venv/bin/python speed.py 128 1024 --steps 200 4000
    .venv/bin/python speed.py 128 --steps 400 --mode grad --chunk 100
"""
import argparse
import json
import os
import resource
import subprocess
import sys
import time

import sim  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np

from sim import brain, worm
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


def one(n, steps, mode, chunk, runs):
    genes = jnp.asarray(load("genes")["test"])
    setup = batch(n, steps)
    if mode == "fwd":
        f = jax.jit(lambda g, s: worm.rollout(g, A, *s, keep=("speed",))["speed"].mean())
    else:
        f = jax.jit(jax.grad(lambda g, s: worm.rollout(g, A, *s, keep=("speed",), chunk=chunk)["speed"].mean()))
    t = time.perf_counter()
    c = f.lower(genes, setup).compile()
    compiled = time.perf_counter() - t
    best, cpu = float("inf"), float("inf")
    for _ in range(runs):
        t, u = time.perf_counter(), time.process_time()
        out = jax.block_until_ready(c(genes, setup))
        best, cpu = min(best, time.perf_counter() - t), min(cpu, time.process_time() - u)
    assert np.isfinite(np.asarray(out)).all()
    return dict(n=n, steps=steps, mode=mode, chunk=chunk, compile=round(compiled, 1), run=round(best, 3),
                rate=round(n * steps / best),
                cpu_us=round(cpu / (n * steps) * 1e6, 2), peak_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20),
                load=round(os.getloadavg()[0]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("sizes", type=int, nargs="+")
    p.add_argument("--steps", type=int, nargs="+", default=[200])
    p.add_argument("--mode", nargs="+", default=["fwd", "grad"])
    p.add_argument("--chunk", type=int, default=100)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--one", action="store_true")
    a = p.parse_args()
    if a.one:
        print(json.dumps(one(a.sizes[0], a.steps[0], a.mode[0], a.chunk, a.runs)), flush=True)
        sys.exit()
    print("XLA_FLAGS", os.environ.get("XLA_FLAGS"), flush=True)
    for mode in a.mode:
        for steps in a.steps:
            for n in a.sizes:
                cmd = [sys.executable, __file__, str(n), "--steps", str(steps), "--mode", mode, "--chunk",
                       str(a.chunk), "--runs", str(a.runs), "--one"]
                subprocess.run(cmd, check=True)
