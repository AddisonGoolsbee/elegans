"""Worm steps a second with slopes through the engine, where Rust lives forwards and backwards and JAX takes the
slopes of `loss.shape` along the curvature, next to `study` in the same build. Best of three, and peak memory past
what the imports take.

    RAYON_NUM_THREADS=8 .venv/bin/python engine_speed.py 128 --seconds 40 --route engine
"""
import argparse
import os
import resource
import time
from pathlib import Path

import sim  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np

import engine
from sim import loss

ROOT = Path(__file__).resolve().parent.parent
slopes = jax.jit(jax.value_and_grad(loss.shape), static_argnums=2)


def through_engine(genes, seeds, seconds, chunk):
    t = [time.perf_counter()]
    life = engine.Life(genes, seeds, seconds, keep=["curvature"], chunk=chunk)
    t.append(time.perf_counter())
    c = jnp.asarray(life.trajectory["curvature"]).block_until_ready()
    t.append(time.perf_counter())
    _, s = slopes(c, jnp.asarray(life.facts["way"]), int(life.facts["span"][0]))
    s.block_until_ready()
    t.append(time.perf_counter())
    s = np.asarray(s)
    t.append(time.perf_counter())
    life.back({"curvature": s})
    t.append(time.perf_counter())
    return np.diff(t)


def through_study(genes, seeds, seconds):
    t = time.perf_counter()
    engine.study(genes, seeds, seconds, [float(n == "shape") for n in engine.TERMS])
    return np.array([time.perf_counter() - t])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("worms", type=int)
    p.add_argument("--seconds", type=float, default=40.0)
    p.add_argument("--route", choices=["engine", "study"], required=True)
    p.add_argument("--chunk", type=int, default=100)
    a = p.parse_args()
    genes = engine.genome(str(ROOT / "tests/brain.json"))
    seeds = list(range(1, a.worms // engine.LANES + 1))
    steps = a.worms * int(a.seconds * 100)
    base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    runs = []
    for _ in range(3):
        load = os.getloadavg()[0]
        t = through_engine(genes, seeds, a.seconds, a.chunk) if a.route == "engine" else through_study(genes, seeds, a.seconds)
        runs.append((t.sum(), t, load))
        print(f"  {t.sum():.1f}s at load {load:.0f}", flush=True)
    total, t, load = min(runs, key=lambda r: r[0])
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(f"{a.route} {a.worms} worms {a.seconds:.0f}s, {os.environ.get('RAYON_NUM_THREADS')} threads, load {load:.0f}: "
          f"{steps / total:.0f} steps/s, peak {peak:.0f} MB over {base:.0f} at the start, {(peak - base) / a.worms:.2f} MB/worm")
    if a.route == "engine":
        parts = ["forward", "to JAX", "loss slopes", "to numpy", "back"]
        print("  " + ", ".join(f"{n} {x:.2f}s ({100 * x / total:.1f}%)" for n, x in zip(parts, t)))
