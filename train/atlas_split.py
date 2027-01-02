# /// script
# requires-python = ">=3.11"
# dependencies = ["h5py", "numpy"]
# ///
"""Splits the poke atlas pairs that `data/atlas.py` scores into a train half and a test half, two ways: by pair at
random, and by the poked neuron's class. Writes `atlas_pairs.csv`.

    uv run atlas_split.py ../../../../data/raw/funatlas.h5
"""
import csv, json, pathlib, sys
import h5py, numpy as np

here = pathlib.Path(__file__).parent
brain = json.load(open(here.parent / "data" / "brain.json"))
names, kinds = ([n[k] for n in brain["neurons"]] for k in ("name", "class"))
N = len(names)
f = h5py.File(sys.argv[1])
at = [names.index({"AWCOF": "AWCL", "AWCON": "AWCR"}.get(n.decode(), n.decode())) for n in f["neuron_ids"][:]]


def real(table):
    full = np.full((N, N), np.nan)
    full[np.ix_(at, at)] = f["wt"][table][:]
    return full


q, q_none = real("q"), real("q_eq")
twins = np.array([[a == b for a in kinds] for b in kinds])
answers, silent = (q < 0.05) & ~twins, (q_none < 0.05) & ~(q < 0.05) & ~twins
print(f"{answers.sum()} pairs answer, {silent.sum()} don't")

rng = np.random.default_rng(0)
responder, poked = np.nonzero(answers | silent)
by_pair = rng.permutation(len(poked)) < len(poked) // 2

classes = sorted({kinds[j] for j in poked})
count = {c: answers[:, [j for j in range(N) if kinds[j] == c]].sum() for c in classes}
side, held = {}, [0, 0]
for c in sorted(rng.permutation(classes), key=lambda c: -count[c]):
    s = int(held[1] < held[0])
    side[c] = s
    held[s] += count[c]
by_class = np.array([side[kinds[j]] == 0 for j in poked])

with open(here / "atlas_pairs.csv", "w", newline="") as out:
    w = csv.writer(out)
    w.writerow(["responder", "poked", "label", "by_pair", "by_class"])
    for i, j, p, c in zip(responder, poked, by_pair, by_class):
        w.writerow([names[i], names[j], "answers" if answers[i, j] else "silent", "train" if p else "test",
                    "train" if c else "test"])
for way, s in [("by pair", by_pair), ("by class", by_class)]:
    a = answers[responder, poked]
    print(f"{way}: train {a[s].sum()} answer {(~a[s]).sum()} silent, test {a[~s].sum()} answer {(~a[~s]).sum()} silent")
print(f"{len(classes)} poked classes, {sum(v == 0 for v in side.values())} train")
