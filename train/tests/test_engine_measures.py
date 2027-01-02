import os
from pathlib import Path

os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2")

import numpy as np

import engine
import engine_measures as E
import measures as M

ROOT = Path(__file__).resolve().parents[2]


def test_measures_have_slopes_through_the_engine():
    genes = engine.genome(str(ROOT / "models/worm.json"))
    life = engine.Life(genes, [1, 2, 4], 40.0, keep=list(E.PARTS))
    print()
    taken = 0
    for name in M.MEASURES:
        if E.WHO.get(name, "all") is None:
            continue
        value, wants = E.slopes(name, life)
        if value is None:
            print(f"{name:20} no worm here meets what it reads")
            continue
        g = life.back(wants)
        print(f"{name:20} {value:9.3f} on {len(E.worms(name, life.facts, 4000)):2} worms, largest slope {np.abs(g).max():.2e}")
        assert np.isfinite(value) and np.isfinite(g).all() and np.abs(g).max() > 0, name
        taken += 1
    assert taken >= len(M.MEASURES) - 4
