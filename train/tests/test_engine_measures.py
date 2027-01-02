import os
from pathlib import Path

os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2")

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import engine
import engine_measures as E
import measures as M
import situations as S
from sim import brain, worm

ROOT = Path(__file__).resolve().parents[2]
A = brain.Anatomy()


def genes():
    return engine.genome(str(ROOT / "models/worm.json"))


def test_measures_have_slopes_through_the_engine():
    life = engine.Life(genes(), [1, 2, 4], 40.0, keep=list(E.PARTS))
    print()
    taken = 0
    for name in M.MEASURES:
        value, wants = E.slopes(name, life)
        if value is None:
            print(f"{name:20} no worm here meets what it reads")
            continue
        g = life.back(wants)
        print(f"{name:20} {value:9.3f} on {len(E.worms(name, life.facts, 4000)):2} worms, largest slope {np.abs(g).max():.2e}")
        assert np.isfinite(value) and np.isfinite(g).all() and np.abs(g).max() > 0, name
        taken += 1
    assert taken >= len(M.MEASURES) - 2


def onsets(x):
    """Worm and step where each row turns on."""
    on = x > 0
    return set(zip(*np.nonzero(on & ~np.pad(on, ((0, 0), (1, 0)))[:, :-1])))


def test_events_are_when_things_start():
    """Every start seen in the schedules is a listed event, the same step or, for drops that build up and salt
    that fades, one before. Listed drops and touches are on by the next step."""
    life = engine.Life(genes(), list(range(1, 13)), 40.0, keep=["speed"])
    f = life.facts
    ev = f["events"]
    kinds = {n: {(w, k) for w, k, e in ev if e == engine.EVENTS.index(n)} for n in engine.EVENTS}
    fading = np.pad(f["salt_base"][:, :-1] > f["salt_base"][:, 1:], ((0, 0), (1, 0)))
    for name, seen in [("nose drop", onsets(f["drip"][:, :, 0])), ("tail drop", onsets(f["drip"][:, :, 1])),
                       ("front touch", onsets(f["poke"][:, :, 0])), ("rear touch", onsets(f["poke"][:, :, 1])),
                       ("fade", onsets(fading))]:
        listed = kinds[name]
        missed = [(w, k) for w, k in seen if (w, k) not in listed and (w, k - 1) not in listed]
        print(f"{name:12} {len(seen):4} starts seen, {len(listed):4} listed, {len(missed)} missed")
        assert not missed, (name, missed[:5])
    for name, row in [("nose drop", f["drip"][:, :, 0]), ("tail drop", f["drip"][:, :, 1]),
                      ("front touch", f["poke"][:, :, 0]), ("rear touch", f["poke"][:, :, 1])]:
        steps = row.shape[1]
        off = [(w, k) for w, k in kinds[name] if row[w, k] == 0 and (k + 1 >= steps or row[w, k + 1] == 0)]
        assert not off, (name, off[:5])
    assert kinds["rain"] and "repellent" in f


def test_given_life_matches_jax():
    """A dish of every part a given life takes, two salts, repellent landing on the plate, drips and touches: the
    trajectory next to JAX's over a short life, and slopes of a random loss along every part next to autodiff."""
    steps, n = 150, 16
    d = S.Dish(n, steps, np.random.default_rng(3))
    d.grip()
    one = np.stack([np.full(n, 0.8), np.full(n, 0.3), np.full(n, 40.0), np.full(n, 0.4)], -1)
    two = np.stack([np.full(n, -0.6), np.full(n, -0.5), np.full(n, 20.0), np.full(n, 0.8)], -1)
    d.salt = np.stack([one, two], 1).astype(np.float32)
    d.put_repellent(np.full(n, 0.1, np.float32), np.full(n, 0.05, np.float32), np.full(n, 40))
    d.drip[:, 60:90, 0] = 0.4
    d.drip[:, 100:, 1] = 0.3
    d.poke[:, 70:80, 0] = 1.0
    d.salt_base[:] = (5.0 * np.exp(-0.002 * np.arange(steps)))[None]
    dish, heading, noise, schedule, _ = d.rollout_args(11)
    g = genes()
    parts = [p for p, _ in engine.PARTS]
    life = E.live(g, dish, heading, noise, schedule, parts, chunk=7)
    roll = lambda g: worm.rollout(g, A, dish, heading, noise, schedule, keep=tuple(parts))
    theirs = jax.jit(roll)(jnp.asarray(g))
    print()
    for p in ("center", "angle", "level", "senses"):
        err = np.abs(np.asarray(theirs[p]) - life.trajectory[p]).reshape(n, steps, -1).max(axis=(0, 2))
        print(f"{p:9} off by {err[9]:.1e} at step 10, {err[99]:.1e} at 100")
        assert err[:100].max() < 1e-3, p
    rng = np.random.default_rng(0)
    cot = {p: rng.standard_normal(life.trajectory[p].shape).astype(np.float32) for p in parts}
    pull = jax.jit(lambda g, c: jax.vjp(roll, g)[1](c)[0])
    zero = {p: jnp.zeros_like(c) for p, c in cot.items()}
    for p in parts:
        ours, want = life.back({p: cot[p]}), np.asarray(pull(jnp.asarray(g), {**zero, p: jnp.asarray(cot[p])}))
        cos = float(ours @ want / np.linalg.norm(ours) / np.linalg.norm(want))
        ratio = float(np.linalg.norm(ours) / np.linalg.norm(want))
        print(f"{p:9} cosine {cos:.6f}, norm ratio {ratio:.6f}")
        assert cos > 0.999 and abs(ratio - 1.0) < 0.01, p


def kind_life(name, g):
    """16 worms of a kind on a quick life through the engine, placed by a twin where the kind asks for one."""
    keep = S.keep(name, quick=True)
    args = S.make(name, 16, 11, quick=True)
    if S.KINDS[name].twin:
        twin = E.live(g, *args[:4], keep)
        args = S.make(name, 16, 11, quick=True, twin=twin.trajectory)
    return E.live(g, *args[:4], keep), args[4]


@pytest.mark.parametrize("name", list(S.KINDS))
def test_every_measure_has_slopes_on_every_kind(name):
    g = genes()
    life, info = kind_life(name, g)
    print()
    for m in S.KINDS[name].measures:
        value, wants = E.take(m, life.trajectory, info)
        slope = life.back(wants)
        print(f"{name:12} {m:20} {value:9.3f}, largest slope {np.abs(slope).max():.2e}")
        assert np.isfinite(value) and np.isfinite(slope).all() and np.abs(slope).max() > 0, m
