"""`examples/atlas.rs`: poke each neuron of a held brain and read how the others answer, and `data/atlas.py`'s score."""
import csv
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import brain
from .brain import JOINTS, NEURONS

WARM, LONG, SPAN, PUSH, SEED = 2000, 50, 500, 3.0, 7
PAIRS = Path(__file__).resolve().parents[1] / "atlas_pairs.csv"


def labels(a, path=PAIRS):
    """Answering and silent pairs as [responder, poked] masks, and each split's train side."""
    answers, silent = np.zeros((NEURONS, NEURONS), bool), np.zeros((NEURONS, NEURONS), bool)
    train = {"by_pair": np.zeros((NEURONS, NEURONS), bool), "by_class": np.zeros((NEURONS, NEURONS), bool)}
    for r in csv.DictReader(open(path)):
        i, j = a.index[r["responder"]], a.index[r["poked"]]
        (answers if r["label"] == "answers" else silent)[i, j] = True
        for way in train:
            train[way][i, j] = r[way] == "train"
    return answers, silent, train


def picks(x, answers, silent):
    """`data/atlas.py` `picks`: how often an answering pair outranks a silent one, ties counting half."""
    a, z = np.abs(x[answers]), np.abs(x[silent])
    _, inv, c = np.unique(np.concatenate([a, z]), return_inverse=True, return_counts=True)
    rank = (np.cumsum(c) - (c - 1) / 2)[inv]
    return (rank[: len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(z))


def run(step, carry, ks, chunk=50):
    """`lax.scan` over steps `ks` whose reverse pass keeps only every chunk-th state and runs the rest again."""

    @jax.checkpoint
    def part(c, ks):
        return jax.lax.scan(step, c, ks)[0], None

    return jax.lax.scan(part, carry, ks.reshape(-1, chunk))[0]


def settle(b, senses, noise):
    """One lane from a fresh mind through the quiet first 20 s."""
    still = jnp.zeros(JOINTS)

    def step(c, k):
        m, n = c
        return brain.mind_step(b, m, senses, still, k, n), None

    return run(step, (brain.mind_start(), noise), jnp.arange(WARM))


def follow(b, senses, m, n, push):
    """One lane for the 5 s after the quiet start, `push` injected for the first half second. Returns the mean
    firing of each neuron and the mean of its square."""
    still = jnp.zeros(JOINTS)

    def step(c, k):
        m, n, total, sq = c
        fire = brain.release(m["level"])
        on = dict(b, bias=b["bias"] + jnp.where(k < WARM + LONG, push, 0.0))
        m, n = brain.mind_step(on, m, senses, still, k, n)
        return (m, n, total + fire / SPAN, sq + fire * fire / SPAN), None

    zero = jnp.zeros(NEURONS)
    return run(step, (m, n, zero, zero), jnp.arange(WARM, WARM + SPAN))[2:]


def respond(genes, a, senses, poked, lanes=16):
    """The atlas answer of every neuron [responder] to a poke of each neuron in `poked`, over the first `lanes`
    lanes of seed 7: the change in mean firing over the spread at rest."""
    b = brain.compile(a, genes)
    noise = jnp.asarray(brain.seeds(SEED))[:lanes]
    m, n = jax.vmap(lambda n: settle(b, senses, n))(noise)
    lane = lambda push: jax.vmap(lambda m, n: follow(b, senses, m, n, push))(m, n)
    rest, sq = lane(jnp.zeros(NEURONS))
    var = (sq - rest * rest).mean(0)
    spread = jnp.where(var > 0.0, jnp.sqrt(jnp.where(var > 0.0, var, 1.0)), 0.0)
    pushes = PUSH * jax.nn.one_hot(poked, NEURONS)
    total = jax.lax.map(lambda p: lane(p)[0].mean(0), pushes, batch_size=16)
    return ((total - rest.mean(0)) / (spread + 0.01)).T
