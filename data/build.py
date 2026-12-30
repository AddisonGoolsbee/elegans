# /// script
# requires-python = ">=3.11"
# dependencies = ["openpyxl"]
# ///
"""Turn the published wiring, transmitter and receptor tables into data/brain.json.

    uv run data/build.py
"""
import collections, csv, io, json, pathlib, re, urllib.parse, urllib.request, warnings
import openpyxl

warnings.filterwarnings("ignore")
here = pathlib.Path(__file__).parent
raw = here / "raw"
raw.mkdir(exist_ok=True)
TOOLBOX = "https://raw.githubusercontent.com/openworm/ConnectomeToolbox/main/cect/data/"
SOURCES = {
    "wiring.csv": TOOLBOX + "herm_full_edgelist.csv",
    "transmitters.xlsx": TOOLBOX + "elife-95402-supp2-v1.xlsx",
    "amines.csv": TOOLBOX + "edgelist_MA.csv",
    "peptides.csv": TOOLBOX + "edgelist_NP.csv",
    "cells.csv": TOOLBOX + "all_cell_info.csv",
    "signs.xlsx": "https://doi.org/10.1371/journal.pcbi.1007974.s003",
}
for name, url in SOURCES.items():
    if not (raw / name).exists():
        req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
        (raw / name).write_bytes(urllib.request.urlopen(req, timeout=120).read())


def sheet(file, title=None):
    book = openpyxl.load_workbook(raw / file, read_only=True, data_only=True)
    return list((book[title] if title else book.worksheets[0]).iter_rows(values_only=True))


def unpad(n):
    return re.sub(r"^([A-Z]+)0(\d)$", r"\1\2", n.strip())


transmitter, group = {}, {}
rows = sheet("transmitters.xlsx")
col = rows[3].index("Neurotransmitter(s)")
current = None
for r in rows[4:]:
    current = r[1] or current
    if r[2] and r[3]:
        # DB1 and DB3 carry both of their published numbers here.
        n = r[2].strip().split("/")[0]
        # The two ASE cells sense opposite things, so they are not interchangeable.
        group[n] = n if n in ("ASEL", "ASER") else current.strip()
        transmitter[n] = (r[col] or "").strip()
assert len(group) == 302, len(group)
names = list(group)
index = {n: i for i, n in enumerate(names)}


def main_transmitter(n):
    for t in ("GABA", "Glu", "ACh"):
        if t in transmitter[n]:
            return t
    return "other"


predicted = {
    (unpad(r[0]), unpad(r[3])): r[16]
    for r in sheet("signs.xlsx", "5. Sign prediction")[2:]
    if r[0] and r[3] and r[5] == "chemical"
}


def sign(a, b):
    """+1 or -1 when transmitter and receptors settle it, 0 when they don't."""
    t, p = main_transmitter(a), predicted.get((a, b))
    if t == "GABA":
        return -1
    if t in ("ACh", "Glu"):
        return {"+": 1, "-": -1}.get(p, 0)
    return 0


chemical, gaps, muscles, other = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
for a, b, w, kind in list(csv.reader(io.StringIO((raw / "wiring.csv").read_text())))[1:]:
    a, b, w, kind = unpad(a), unpad(b), int(w), kind.strip()
    if a not in index:
        continue
    m = re.fullmatch(r"([dv])BWM([LR])(\d+)", b)
    if b in index:
        if a == b:
            continue
        if kind == "chemical":
            chemical[a, b] += w
        else:
            gaps[tuple(sorted((a, b)))] = max(gaps[tuple(sorted((a, b)))], w)
    elif kind == "chemical" and m:
        muscles[a, m[1].upper() + m[2] + m[3]] += w
    elif kind == "chemical":
        other[a, b] += w

rows_innervated = collections.defaultdict(list)
for (a, m), w in muscles.items():
    rows_innervated[a].append((int(m[2:]), w))
cells = {unpad(r[0]): r[1] for r in csv.reader(io.StringIO((raw / "cells.csv").read_text()))}
body = [f"{s}{i}" for s in ("DL", "DR", "VL", "VR") for i in range(1, 24 if s == "VL" else 25)]
organs = {
    "pharynx": r"pm\d.*|mc\d.*",
    "vulva": r"vm\d.*|um\d.*",
    "gut": r"mu_.*|int.*",
}
organ = collections.Counter()
for (a, b), w in other.items():
    for k, pat in organs.items():
        if re.fullmatch(pat, b):
            organ[a, k] += w

amines, sources = collections.defaultdict(set), collections.defaultdict(set)
for a, b, t, rec in csv.reader(io.StringIO((raw / "amines.csv").read_text())):
    sources[t].add(index[unpad(a)])
    if unpad(b) in index:
        amines[t, rec].add(index[unpad(b)])

peptides = collections.defaultdict(lambda: (set(), set()))
for a, b, t, rec in csv.reader(io.StringIO((raw / "peptides.csv").read_text())):
    if unpad(a) in index and unpad(b) in index:
        peptides[t, rec][0].add(index[unpad(a)])
        peptides[t, rec][1].add(index[unpad(b)])

# Raise when a sign or class changes what a gene means, so brains from before are refused.
VERSION = 2

out = {
    "version": VERSION,
    "neurons": [
        {
            "name": n,
            "class": group[n],
            "transmitter": main_transmitter(n),
            "kind": cells.get(n, ""),
            "row": round(sum(r * w for r, w in rows_innervated[n]) / sum(w for _, w in rows_innervated[n]), 2)
            if rows_innervated[n]
            else None,
        }
        for n in names
    ],
    "muscles": body,
    "chemical": [[index[a], index[b], w, sign(a, b)] for (a, b), w in sorted(chemical.items())],
    "gap": [[index[a], index[b], w] for (a, b), w in sorted(gaps.items())],
    "neuromuscular": [[index[a], body.index(m), w, -1 if main_transmitter(a) == "GABA" else 1] for (a, m), w in sorted(muscles.items())],
    "organs": [[index[a], k, w] for (a, k), w in sorted(organ.items())],
    "amines": [{"amine": t, "receptor": r, "from": sorted(sources[t]), "to": sorted(v)} for (t, r), v in sorted(amines.items())],
    "peptides": [{"amine": t, "receptor": r, "from": sorted(v[0]), "to": sorted(v[1])} for (t, r), v in sorted(peptides.items())],
}
(here / "brain.json").write_text(json.dumps(out, separators=(",", ":")))

if __name__ == "__main__":
    print(len(names), "neurons,", len(set(group.values())), "classes")
    print(len(out["chemical"]), "chemical,", len(out["gap"]), "gap,", len(out["neuromuscular"]), "neuromuscular")
    print("signs", collections.Counter(e[3] for e in out["chemical"]))
    print("class pairs", len({(group[a], group[b]) for a, b in chemical}), "gap pairs", len({tuple(sorted((group[a], group[b]))) for a, b in gaps}))
    print(len({t for t, _ in peptides}), "neuropeptides,", len(peptides), "peptide-receptor pairs")
    print("transmitters", collections.Counter(main_transmitter(n) for n in names))
