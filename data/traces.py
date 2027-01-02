# /// script
# requires-python = ">=3.11"
# dependencies = ["h5py", "numpy"]
# ///
"""Average how each class of neuron moves around backing up, and against speed and head bend, in real worms. Writes
data/traces.json.

    tar -xjf data/raw/neurons/h5.tar.bz2 -C SOME_EMPTY_DIR
    uv run data/traces.py SOME_EMPTY_DIR data/raw/neurons/label.json.bz2

Same 40 worms and the same scaling as data/neurons.py: each neuron's trace runs from its 2nd to its 98th percentile,
clipped to 0..1. Every curve is averaged within each worm first, then across worms. `agree` is the median, over
random splits of the worms into two halves, of the correlation between the two halves' curves.
"""
import bz2, collections, hashlib, json, pathlib, re, sys
import h5py, numpy as np

HERE = pathlib.Path(__file__).parent
BEFORE, AFTER = 8, 17
CLEAN = 3
SPEED = [-0.09, -0.06, -0.03, 0.0, 0.03, 0.06, 0.09]
BEND = [-0.45, -0.2, 0.0, 0.15, 0.3, 0.5, 0.75]
ENOUGH = 10
WORMS = 10
SPLITS = 200
TUNED = 0.1


def norm(x):
    lo, hi = np.nanpercentile(x, [2, 98])
    return np.clip((x - lo) / (hi - lo), 0, 1)


def events(back, start):
    was, now = (~back, back) if start else (back, ~back)
    return [i for i in range(BEFORE, len(back) - AFTER) if was[i - CLEAN:i].all() and now[i:i + CLEAN].all()]


def binned(x, by, edges, keep):
    which = np.digitize(by, edges)
    return [x[keep & (which == b)].mean() if (keep & (which == b)).sum() >= ENOUGH else np.nan for b in range(len(edges) + 1)]


def worm(path, cells):
    f = h5py.File(path)
    t = f["timing/timestamp_confocal"][:]
    trace = f["gcamp/traces_array_F_F20"][:]
    v, bend = f["behavior/velocity"][:], f["behavior/head_angle"][:]
    back = f["behavior/reversal_vec"][:] > 0
    ahead = ~back & (v > 0.02)
    starts, ends = events(back, True), events(back, False)
    everyone = np.ones(len(v), bool)
    out = {}
    for c, group in cells.items():
        xs = {i: norm(trace[:, int(i) - 1]) for i, n in group}
        x = np.mean(list(xs.values()), axis=0)
        side = lambda s: [xs[i] for i, n in group if n["DV"] == s]
        out[c] = {
            "gap": x[ahead].mean() - x[back].mean(),
            "start": [x[i - BEFORE:i + AFTER + 1] for i in starts],
            "end": [x[i - BEFORE:i + AFTER + 1] for i in ends],
            "speed": binned(x, v, SPEED, everyone),
            "bend": binned(x, bend, BEND, ahead),
            **{f"bend_{s}": binned(np.mean(side(s), axis=0), bend, BEND, ahead) for s in "DV" if side(s)},
        }
    return np.median(np.diff(t)), out


def curve(ws, key):
    if key in ("start", "end"):
        return np.mean([np.mean(w[key], axis=0) for w in ws if w[key]], axis=0)
    have = np.array([w[key] for w in ws if key in w], float)
    return np.array([np.nan if np.isnan(col).all() else np.nanmean(col) for col in have.T])


def agree(ws, key, rng):
    rs = []
    for _ in range(SPLITS):
        order = rng.permutation(len(ws))
        a, b = (curve([ws[i] for i in half], key) for half in np.array_split(order, 2))
        ok = ~np.isnan(a) & ~np.isnan(b)
        rs.append(np.corrcoef(a[ok], b[ok])[0, 1])
    return float(np.median(rs))


def main():
    h5, labels = pathlib.Path(sys.argv[1]), sys.argv[2]
    names = json.loads(bz2.open(labels).read())["data"]
    brain = {n["class"] for n in json.loads((HERE / "brain.json").read_text())["neurons"]}
    known = re.findall(r'\("(\w+)"', (HERE.parent / "src/life.rs").read_text().split("pub const KNOWN")[1].split("];")[0])
    seen, frames = collections.defaultdict(list), []
    for w in sorted(names):
        cells = collections.defaultdict(list)
        for i, n in names[w]["idx_neuron-label"].items():
            cells[n["neuron_class"]].append((i, n))
        dt, out = worm(h5 / f"{w}-data.h5", cells)
        frames.append(dt)
        for c, v in out.items():
            seen[c].append(v)
    frame = float(np.median(frames))
    assert max(abs(f - frame) for f in frames) < 0.01, frames
    classes = {}
    for c, ws in sorted(seen.items()):
        if c not in brain or len(ws) < WORMS:
            continue
        rng = np.random.default_rng(int(hashlib.sha256(c.encode()).hexdigest()[:8], 16))
        gap = float(np.mean([w["gap"] for w in ws]))
        r3 = lambda a: [None if np.isnan(x) else round(float(x), 3) for x in a]
        row = {"worms": len(ws), "gap": round(gap, 3), "turns": abs(gap) >= TUNED}
        for k in ("start", "end"):
            row[k] = {"mean": r3(curve(ws, k)), "events": sum(len(w[k]) for w in ws), "worms": sum(bool(w[k]) for w in ws)}
        for k in ("speed", "bend", "bend_D", "bend_V"):
            if any(k in w for w in ws):
                row[k] = {"mean": r3(curve(ws, k)), "worms": sum(k in w for w in ws)}
        row["agree"] = {k: round(agree(ws, k, rng), 3) for k in ("start", "end", "speed", "bend")}
        classes[c] = row
    assert all(k in classes for k in known), known
    train = []
    for turns in (True, False):
        group = sorted((c for c in classes if classes[c]["turns"] == turns), key=lambda c: hashlib.sha256(c.encode()).hexdigest())
        want = round(2 * len(group) / 3)
        picks = [c for c in group if c in known]
        train += picks + [c for c in group if c not in known][:max(0, want - len(picks))]
    out = {
        "source": "Atanas, Kim et al. 2023, 40 NeuroPAL worms, zenodo 19388374",
        "frame_s": round(frame, 3),
        "event_s": [round((i - BEFORE) * frame, 2) for i in range(BEFORE + AFTER + 1)],
        "speed_edges_mm_s": SPEED,
        "bend_edges_rad": BEND,
        "notes": [
            "activity: F/F20 trace scaled per neuron from its 2nd to 98th percentile, clipped to 0..1, as data/neurons.py",
            "start/end: reversal_vec switching on/off, with 3 frames of the old way before and the new way after, window inside the recording",
            "speed: all frames by signed velocity; bend: forward frames only (not reversing, velocity > 0.02) by head_angle as stored",
            "bend_D/bend_V: only the cells labeled dorsal or ventral; the class mean mixes both",
            "bend sign: SMDV cells rise with head_angle in 36 of 38 worms, SMDD cells fall in 21 of 24; which side that is anatomically is not checked",
            "the top bend bin holds turns right after reversals, so reversal neurons read high there",
            "imaging 1.7 Hz volumes with NLS-GCaMP7f, half decay under 1 s; the fastest 20 to 80% swings in these averages take 1.2 s",
            "agree: median over 200 random halvings of the worms of the correlation between the halves' curves; blind to size",
            "turns: |mean ahead - mean back| >= 0.1 of range; split balances it",
        ],
        "split": {"train": sorted(train), "held_out": sorted(c for c in classes if c not in train)},
        "classes": classes,
    }
    (HERE / "traces.json").write_text(json.dumps(out, separators=(",", ":")) + "\n")
    for c, row in classes.items():
        print(f"{c:5} {row['worms']:3} {row['start']['events']:5} {row['end']['events']:5} gap {row['gap']:+.2f} agree " + " ".join(f"{k} {v:+.2f}" for k, v in row["agree"].items()))


main()
