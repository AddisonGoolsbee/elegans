import json
import subprocess
from pathlib import Path

import jax.numpy as jnp
import numpy as np

import sim  # noqa: F401
from sim import brain, poke

A = brain.Anatomy()
ROOT = Path(__file__).resolve().parents[2]


def test_picks_is_the_rank_score():
    rng = np.random.default_rng(0)
    x = np.round(rng.normal(size=(40, 40)), 1)
    answers, silent = rng.random((40, 40)) < 0.1, rng.random((40, 40)) < 0.5
    silent &= ~answers
    a, z = np.abs(x[answers])[:, None], np.abs(x[silent])[None, :]
    assert np.isclose(poke.picks(x, answers, silent), ((a > z) + 0.5 * (a == z)).mean())


def test_pokes_match_rust(tmp_path):
    """`cargo build --release --example atlas` and `cargo build --release` in train/settle, into the root target."""
    csv = tmp_path / "pokes.csv"
    subprocess.run([ROOT / "target/release/examples/atlas", "start", csv, "3", "50", "500", "7"], check=True, cwd=ROOT)
    held = json.loads(subprocess.run([ROOT / "target/release/settle", "start"], check=True, capture_output=True,
                                     text=True, cwd=ROOT).stdout)
    rows = [line.split(",") for line in csv.read_text().split()]
    rust = np.array([r[1:] for r in rows[1:]], dtype=float).T
    answers, silent, _ = poke.labels(A)
    poked = np.nonzero((answers | silent).any(0))[0]
    got = np.asarray(poke.respond(jnp.asarray(held["genes"], jnp.float32), A, jnp.asarray(held["senses"], jnp.float32),
                                  jnp.asarray(poked)))
    assert np.abs(got - rust[:, poked]).max() < 1e-4
    x = np.zeros_like(rust)
    x[:, poked] = got
    assert abs(poke.picks(x, answers, silent) - poke.picks(rust, answers, silent)) < 1e-3
