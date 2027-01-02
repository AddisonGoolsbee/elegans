"""Reads what `cargo run --release --example dump -- train/out` writes."""
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent.parent / "out"


def load(name, folder=OUT):
    index = json.loads((folder / f"{name}.json").read_text())
    data = np.fromfile(folder / f"{name}.bin", dtype="<f4")
    out = {}
    for key, v in index.items():
        n = int(np.prod(v["shape"]))
        out[key] = data[v["at"] : v["at"] + n].reshape(v["shape"])
    return out


def lanes_first(a):
    """Rust keeps the 16 worms innermost: [steps, n, lanes] becomes [lanes, steps, n]."""
    return np.moveaxis(a, -1, 0)
