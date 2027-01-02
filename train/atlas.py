"""Train the brain to answer pokes as real worms do, on one half of the atlas pairs, and score both halves.

    CARGO_TARGET_DIR=target cargo build --release --manifest-path train/settle/Cargo.toml
    target/release/settle models/worm.json > runs/worm.settled.json
    uv run python atlas.py score runs/worm.settled.json
    uv run python atlas.py train runs/worm.settled.json by_class runs/worm-by_class.json 300 0.02 0 32 8

`settle` (train/settle) gives the genes, their limits and the senses the held worm has, the same as `atlas.rs`.
"""
import functools
import json
import pickle
import subprocess
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

import sim  # noqa: F401
from sim import brain, poke

A = brain.Anatomy()
ANSWERS, SILENT, TRAIN = poke.labels(A)
POKED = np.nonzero((ANSWERS | SILENT).any(0))[0]
WAYS = ("by_pair", "by_class")
SETTLE = Path(__file__).resolve().parents[1] / "target" / "release" / "settle"
respond = jax.jit(lambda g, s: poke.respond(g, A, s, jnp.asarray(POKED)))


def table(x):
    out = {"all": poke.picks(x, ANSWERS, SILENT)}
    for way in WAYS:
        for side, m in (("train", TRAIN[way]), ("test", ~TRAIN[way])):
            out[f"{way} {side}"] = poke.picks(x, ANSWERS & m, SILENT & m)
    return out


def full(genes, senses):
    x = np.zeros((brain.NEURONS, brain.NEURONS))
    x[:, POKED] = np.asarray(respond(jnp.asarray(genes, jnp.float32), jnp.asarray(senses, jnp.float32)))
    return x


def show(label, t):
    print(f"{label:24} " + "  ".join(f"{k} {v:.3f}" for k, v in t.items()), flush=True)


def read(path):
    d = json.load(open(path))
    lo = np.array([-np.inf if l is None else l for l, _ in d["limits"]], np.float32)
    hi = np.array([np.inf if h is None else h for _, h in d["limits"]], np.float32)
    return d, np.array(d["genes"], np.float32), lo, hi


def write(d, genes, path):
    secs = {n: [round(float(g), 4) for g in genes[s:e]] for n, s, e in d["sections"]}
    json.dump({"wiring": d["wiring"], "generation": 0, "genes": secs, "history": []}, open(path, "w"))


def moved(d, before, after):
    for n, s, e in d["sections"]:
        dg = np.abs(after[s:e] - before[s:e])
        print(f"  {n:11} {e - s:5} genes  mean {dg.mean():.4f}  rms {np.sqrt((dg * dg).mean()):.4f}  max {dg.max():.3f}")


@functools.cache
def loss_of(way, cols, lanes):
    ia, ja = np.nonzero(ANSWERS & TRAIN[way])
    iz, jz = np.nonzero(SILENT & TRAIN[way])

    def loss(genes, senses, picked):
        col = jnp.full(brain.NEURONS, -1).at[picked].set(jnp.arange(cols))
        ca, cz = col[ja], col[jz]
        x = poke.respond(genes, A, senses, picked, lanes)
        v = jnp.log(jnp.sqrt(x * x + 1e-12) + 1e-5)
        va, vz = v[ia, jnp.maximum(ca, 0)], v[iz, jnp.maximum(cz, 0)]
        w = (ca >= 0)[:, None] & (cz >= 0)[None, :]
        return jnp.sum(jnp.where(w, jax.nn.softplus(vz[None, :] - va[:, None]), 0.0)) / jnp.sum(w)

    pool = np.unique(np.concatenate([ja, jz]))
    return jax.jit(jax.value_and_grad(loss)), pool


def atlas_loss(senses, rng, way="by_class", cols=32, lanes=8):
    """Genes in, the ranking loss on `way`'s train half and its slope along the genes out. Each call pokes `cols`
    train side neurons drawn from `rng`, over `lanes` lanes, holding the worm at `senses`."""
    step, pool = loss_of(way, cols, lanes)
    senses = jnp.asarray(senses, jnp.float32)
    return lambda genes: step(jnp.asarray(genes, jnp.float32), senses, jnp.asarray(rng.choice(pool, cols, replace=False)))


def settle(d, genes, out):
    """The senses `atlas.rs` would hold these genes at, from `train/settle`."""
    write(d, genes, out)
    got = subprocess.run([SETTLE, out], check=True, capture_output=True, text=True).stdout
    return jnp.asarray(json.loads(got)["senses"], jnp.float32)


def train(path, way, out, steps, rate, pull, cols, lanes, every=25):
    """Adam on the atlas loss. `pull` draws each gene back toward where it started, by `rate * pull` of the way each
    step, so genes settle within about 1 / `pull` of the start."""
    d, start, lo, hi = read(path)
    opt = optax.adam(rate)
    keep = Path(out).with_suffix(".ckpt")
    if keep.exists():
        k0, g, state, rng, best = pickle.loads(keep.read_bytes())
        senses = settle(d, np.asarray(g), out + ".now")
        print(f"carrying on from step {k0}", flush=True)
    else:
        g = jnp.asarray(start)
        state, rng, k0 = opt.init(g), np.random.default_rng(1), 0
        senses = jnp.asarray(d["senses"], jnp.float32)
        score = table(full(start, senses))
        show("step 0", score)
        best = (score[f"{way} train"], start)
    step = atlas_loss(senses, rng, way, cols, lanes)
    for k in range(k0 + 1, steps + 1):
        t, cpu = time.time(), time.process_time()
        v, grad = step(g)
        assert np.isfinite(float(v)) and bool(jnp.isfinite(grad).all()), "loss or slope went non finite"
        up, state = opt.update(grad, state, g)
        g = optax.apply_updates(g, up)
        g = jnp.clip(g - rate * pull * (g - start), lo, hi)
        print(f"step {k} loss {float(v):.4f} {time.time() - t:.1f}s {time.process_time() - cpu:.1f}s cpu", flush=True)
        if k % every == 0:
            now = np.asarray(g)
            senses = settle(d, now, out + ".now")
            step = atlas_loss(senses, rng, way, cols, lanes)
            score = table(full(now, senses))
            show(f"step {k}", score)
            if score[f"{way} train"] > best[0]:
                best = (score[f"{way} train"], now.copy())
            with open(Path(out).with_suffix(".seen"), "ab") as f:
                pickle.dump((k, score, now), f)
        if k % 5 == 0:
            keep.write_bytes(pickle.dumps((k, g, state, rng, best)))
    print(f"kept train half {best[0]:.3f}")
    write(d, best[1], out)
    moved(d, start, best[1])


if __name__ == "__main__":
    if sys.argv[1] == "score":
        for path in sys.argv[2:]:
            d, genes, _, _ = read(path)
            show(path.split("/")[-1], table(full(genes, d["senses"])))
    elif sys.argv[1] == "csv":
        for path in sys.argv[2:]:
            rows = [line.split(",") for line in open(path).read().split()]
            assert rows[0][1:] == [n["name"] for n in A.neurons]
            show(path.split("/")[-1], table(np.array([r[1:] for r in rows[1:]], dtype=float).T))
    elif sys.argv[1] == "moved":
        d, before, _, _ = read(sys.argv[2])
        moved(d, before, read(sys.argv[3])[1])
    elif sys.argv[1] == "train":
        train(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), float(sys.argv[6]), float(sys.argv[7]),
              int(sys.argv[8]), int(sys.argv[9]))
