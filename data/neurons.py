# /// script
# requires-python = ">=3.11"
# dependencies = ["h5py", "numpy"]
# ///
"""Measure how much each class of neuron fires while real worms crawl ahead and back up. Writes data/neurons.csv.

    uv run data/neurons.py

Downloads 40 brain recordings of freely crawling worms with named neurons (Atanas, Kim et al. 2023, zenodo 19388374).
"""
import bz2, collections, io, json, pathlib, tarfile, urllib.request
import h5py, numpy as np

RAW = pathlib.Path(__file__).parent / "raw/neurons"
FILES = {"label.json.bz2": "neuropal_label.json.bz2", "h5.tar.bz2": "processed_h5.tar.bz2"}

def fetch():
    RAW.mkdir(parents=True, exist_ok=True)
    for ours, theirs in FILES.items():
        if not (RAW / ours).exists():
            urllib.request.urlretrieve(f"https://zenodo.org/api/records/19388374/files/{theirs}/content", RAW / ours)

def main():
    fetch()
    names = json.loads(bz2.open(RAW / "label.json.bz2").read())["data"]
    seen = collections.defaultdict(list)
    with tarfile.open(RAW / "h5.tar.bz2") as tar:
        for part in tar:
            worm = pathlib.Path(part.name).name.removesuffix("-data.h5")
            if worm not in names:
                continue
            f = h5py.File(io.BytesIO(tar.extractfile(part).read()))
            trace = f["gcamp/traces_array_F_F20"][:]
            back = f["behavior/reversal_vec"][:] > 0
            ahead = ~back & (f["behavior/velocity"][:] > 0.02)
            for i, n in names[worm]["idx_neuron-label"].items():
                x = trace[:, int(i) - 1]
                lo, hi = np.nanpercentile(x, [2, 98])
                x = np.clip((x - lo) / (hi - lo), 0, 1)
                seen[n["neuron_class"]].append((worm, x[ahead].mean(), x[back].mean()))
    rows = ["class,worms,ahead,back,spread"]
    for c, v in sorted(seen.items()):
        worms = len({x[0] for x in v})
        if worms >= 10:
            a, b = np.array([x[1:] for x in v], float).T
            rows.append(f"{c},{worms},{a.mean():.3f},{b.mean():.3f},{(a - b).std():.3f}")
    (RAW.parent.parent / "neurons.csv").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))

main()
