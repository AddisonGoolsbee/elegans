# /// script
# requires-python = ">=3.11"
# dependencies = ["h5py", "numpy"]
# ///
"""Score how our neurons answer pokes against real worms (Randi et al. 2023, doi.org/10.1038/s41586-023-06683-4).

    target/release/examples/atlas models/worm.json runs/pokes.csv 3 50 500 7
    uv run data/atlas.py runs/pokes.csv

Single answers in real worms are too noisy to compare sizes, so this asks whether ours picks the pairs that clearly
answer over the pairs that clearly don't (0.5 is chance), and whether it goes the same way. Never train on it.
"""
import hashlib, io, json, pathlib, sys, urllib.request, zipfile
import h5py, numpy as np

here = pathlib.Path(__file__).parent
atlas = here / "raw" / "funatlas.h5"
if not atlas.exists():
    files = json.load(urllib.request.urlopen("https://pypi.org/pypi/wormneuroatlas/0.0.7.3/json"))["urls"]
    wheel = urllib.request.urlopen(next(u["url"] for u in files if u["filename"].endswith(".whl"))).read()
    assert hashlib.sha256(wheel).hexdigest().startswith("166289031784c956")
    atlas.write_bytes(zipfile.ZipFile(io.BytesIO(wheel)).read("wormneuroatlas/data/funatlas.h5"))

brain = json.load(open(here / "brain.json"))
names, kinds = ([n[k] for n in brain["neurons"]] for k in ("name", "class"))
N = len(names)
f = h5py.File(atlas)
at = [names.index({"AWCOF": "AWCL", "AWCON": "AWCR"}.get(n.decode(), n.decode())) for n in f["neuron_ids"][:]]


def real(table):
    full = np.full((N, N), np.nan)
    full[np.ix_(at, at)] = f["wt"][table][:]
    return full


size, q, q_none = real("dFF"), real("q"), real("q_eq")
twins = np.array([[a == b for a in kinds] for b in kinds])
answers, silent = (q < 0.05) & ~twins, (q_none < 0.05) & ~(q < 0.05) & ~twins


def picks(x):
    a, z = np.abs(x[answers]), np.abs(x[silent])
    _, inv, c = np.unique(np.concatenate([a, z]), return_inverse=True, return_counts=True)
    rank = (np.cumsum(c) - (c - 1) / 2)[inv]
    return (rank[: len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(z))


def show(label, x):
    rng = np.random.default_rng(0)
    luck = [picks(x[np.ix_(p, p)]) for p in (rng.permutation(N) for _ in range(30))]
    same = (x[answers] > 0) == (size[answers] > 0)
    up = size[answers] > 0
    print(f"{label:34} {picks(x):.2f}   {np.mean(luck):.2f} ± {np.std(luck):.2f}   {same[up].mean():4.0%} {same[~up].mean():4.0%}")


wires = np.zeros((N, N))
for i, j, n, *_ in brain["chemical"]:
    wires[j, i] += n
for i, j, n in brain["gap"]:
    wires[j, i] += n
    wires[i, j] += n
share = wires / np.maximum(wires.sum(1, keepdims=True), 1)
print(f"{answers.sum()} pairs answer, {silent.sum()} don't, twins left out")
print(f"{'':34} picks  names mixed up   right way, up and down")
show("wiring alone, up to 3 steps", share + share @ share + share @ share @ share)
for path in sys.argv[1:]:
    rows = [line.split(",") for line in open(path).read().split()]
    assert rows[0][1:] == names
    show(pathlib.Path(path).stem, np.array([r[1:] for r in rows[1:]], dtype=float).T)
