# /// script
# requires-python = ">=3.11"
# dependencies = ["h5py", "numpy", "scipy"]
# ///
"""How filmed worms move, as reference numbers for training: speeds, reversals, runs and turns, per worm and pooled.

    uv run data/moves.py [folder of the recordings crawl.py downloads]

Reads the 19 recordings crawl.py downloads and writes data/moves.json. Forward, backward and paused are the
motion_modes the Schafer lab's own feature code (Yemini et al. 2013) put in each file.
"""
import hashlib, json, pathlib, sys
import h5py, numpy as np
from scipy.stats import spearmanr

OFF_FOOD = [1033115, 1033159, 1033177, 1033189, 1033199, 1033201, 1033229, 1033285, 1033287, 1033289, 1033297, 1033327]
ON_FOOD = [1006510, 1011911, 1015707, 1022012, 1022224, 1031737, 1033474]
HELD = {"off food": 3, "on food": 2}
GAP = 0.3
BEFORE = 2.0
AFTER = (3.0, 5.0)
BINS = [0.5, 1.0, 1.5, 2.5, 99.0]
QUANTILES = [0.1, 0.25, 0.5, 0.75, 0.9]
DRAWS = 2000
here = pathlib.Path(__file__).parent
raw = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else here / "raw" / "crawl"


def runs(good):
    edges = np.flatnonzero(np.diff(np.r_[0, good.astype(int), 0]))
    return list(zip(edges[::2], edges[1::2]))


def q(values):
    values = np.asarray(values, float)
    return {"n": len(values), **({f"p{round(p * 100)}": round(float(np.quantile(values, p)), 3) for p in QUANTILES} if len(values) else {})}


def facing(axis, a, b):
    d = axis[a:b].mean(0)
    return np.arctan2(d[1], d[0])


def worm(record):
    with h5py.File(raw / f"{record}.hdf5", "r") as h:
        info = json.loads(h["experiment_info"][()])
        ts = h["features_timeseries"]
        fps = float(ts.attrs["fps"])
        mode, speed, length = ts["motion_modes"], ts["midbody_speed"], ts["length"]
        skeleton = h["coordinates/skeletons"][:].astype(float)
        events = h["features_events/worm_1"]
        turns = {k: float(events[f"{k}_turns_frequency"][0]) for k in ("omega", "upsilon")}
    n, frames = len(mode), np.arange(len(mode))
    seen = np.flatnonzero(~np.isnan(skeleton).any((1, 2)))
    after = np.searchsorted(seen, frames).clip(1, len(seen) - 1)
    near = np.minimum(abs(seen[after] - frames), abs(seen[after - 1] - frames)) <= GAP * fps
    axis = skeleton[seen, 0] - skeleton[seen, -1]
    axis /= np.hypot(*axis.T)[:, None]
    axis = np.stack([np.interp(frames, seen, axis[:, a]) for a in (0, 1)], 1)
    mode = mode.copy()
    for a, b in runs(np.isnan(skeleton).any((1, 2)) & near):
        if 0 < a and b < n and mode[a - 1] == mode[b]:
            mode[a:b] = mode[b]
    size = float(np.nanmedian(length))
    v = speed / size

    reversals, bouts, between, censored = [], [], [], {"reversals": 0, "forward bouts": 0, "between reversals": 0}
    starts = 0
    for s0, s1 in runs(near):
        inside = lambda a, b: s0 < a and b < s1
        back = [(a + s0, b + s0) for a, b in runs(mode[s0:s1] == -1)]
        starts += sum(a > s0 for a, _ in back)
        for a, b in back:
            if not inside(a, b):
                censored["reversals"] += 1
                continue
            r = {"start": round(a / fps, 2), "seconds": round((b - a) / fps, 2), "turn": None}
            pre, post = a - round(BEFORE * fps), (b + round(AFTER[0] * fps), b + round(AFTER[1] * fps))
            if pre >= s0 and post[1] < s1 and not (mode[pre:a] == -1).any() and not (mode[post[0] : post[1]] == -1).any():
                turn = facing(axis, *post) - facing(axis, pre, a)
                r["turn"] = round(float(abs(np.degrees(np.angle(np.exp(1j * turn))))), 1)
            reversals.append(r)
        for a, b in runs(mode[s0:s1] == 1):
            a, b = a + s0, b + s0
            if inside(a, b):
                bouts.append((b - a) / fps)
            else:
                censored["forward bouts"] += 1
        for (_, e), (a, _) in zip(back, back[1:]):
            between.append((a - e) / fps)
        censored["between reversals"] += 2 if back else 1
    minutes = near.sum() / fps / 60
    duration = n / fps
    counts = {}
    for k, f in turns.items():
        c = 0.0 if np.isnan(f) else f * duration
        assert abs(c - round(c)) < 0.01, (record, k, c)
        counts[k] = round(c)
    return {
        "record": record,
        "plate": {
            "food": info["food"],
            "strain": info["strain"],
            "strain description": info["strain_description"],
            "media": info["media"],
            "arena mm": info["arena"]["size"],
            "habituation": info["habituation"],
            "stage": info["stage"],
            "sex": info["sex"],
            "ventral side": info["ventral_side"],
            "recorded": info["timestamp"],
            "tracker": info["tracker"],
            "fps": round(fps, 2),
        },
        "minutes": round(duration / 60, 2),
        "tracked minutes": round(float(minutes), 2),
        "length mm": round(size / 1000, 3),
        "share forward": round(float(np.mean(mode[near] == 1)), 3),
        "share backward": round(float(np.mean(mode[near] == -1)), 3),
        "share paused": round(float(np.mean(mode[near] == 0)), 3),
        "forward speed": v[(mode == 1) & near & ~np.isnan(v)],
        "reverse speed": -v[(mode == -1) & near & ~np.isnan(v)],
        "reversal starts": int(starts),
        "reversals": reversals,
        "forward bouts": bouts,
        "between reversals": between,
        "censored": censored,
        "omega turns": counts["omega"],
        "upsilon turns": counts["upsilon"],
    }


def held(records, k):
    return sorted(sorted(records, key=lambda r: hashlib.sha256(str(r).encode()).hexdigest())[:k])


def pooled(ws, rng):
    """Pooled numbers for a set of worms, each with its 90% range over worms drawn again with replacement."""

    def mid(values):
        values = np.concatenate([np.asarray(v, float).ravel() for v in values])
        return np.median(values) if len(values) else np.nan

    def stats(ws):
        back = [r for w in ws for r in w["reversals"]]
        minutes = sum(w["tracked minutes"] for w in ws)
        return {
            "forward speed": mid(w["forward speed"] for w in ws),
            "reverse speed": mid(w["reverse speed"] for w in ws),
            "reversals per minute": sum(w["reversal starts"] for w in ws) / minutes,
            "reversal seconds": mid([[r["seconds"] for r in back]]),
            "between reversals": mid(w["between reversals"] for w in ws),
            "forward bout": mid(w["forward bouts"] for w in ws),
            "turn": mid([[r["turn"] for r in back if r["turn"] is not None]]),
            "sharp turns per minute": sum(w["omega turns"] + w["upsilon turns"] for w in ws) / sum(w["minutes"] for w in ws),
        }

    point = stats(ws)
    draws = [stats([ws[i] for i in rng.integers(len(ws), size=len(ws))]) for _ in range(DRAWS)]
    back = [r for w in ws for r in w["reversals"]]
    turned = [r for r in back if r["turn"] is not None]
    seconds = np.array([r["seconds"] for r in turned])
    angle = np.array([r["turn"] for r in turned])
    out = {"worms": [w["record"] for w in ws], "tracked minutes": round(sum(w["tracked minutes"] for w in ws), 1)}
    for k, p in point.items():
        d = np.array([x[k] for x in draws], float)
        d = d[~np.isnan(d)]
        out[k] = {
            "value": None if np.isnan(p) else round(float(p), 3),
            "90% over worms": [round(float(np.quantile(d, 0.05)), 3), round(float(np.quantile(d, 0.95)), 3)] if len(d) else None,
        }
    out["forward speed"]["frames"] = q(np.concatenate([w["forward speed"] for w in ws]))
    out["reverse speed"]["frames"] = q(np.concatenate([w["reverse speed"] for w in ws]))
    out["reversals per minute"]["count"] = sum(w["reversal starts"] for w in ws)
    out["reversal seconds"]["all"] = q([r["seconds"] for r in back]) | {"max": max((r["seconds"] for r in back), default=None)}
    out["between reversals"]["all"] = q([b for w in ws for b in w["between reversals"]])
    out["forward bout"]["all"] = q([b for w in ws for b in w["forward bouts"]])
    out["turn"]["by reversal seconds"] = [
        {"seconds": [lo, hi], **q(angle[(seconds >= lo) & (seconds < hi)])} for lo, hi in zip(BINS, BINS[1:])
    ]
    out["turn"]["spearman with seconds"] = round(float(spearmanr(seconds, angle)[0]), 2) if len(turned) > 2 else None
    out["sharp turns per minute"] |= {
        "omega": sum(w["omega turns"] for w in ws),
        "upsilon": sum(w["upsilon turns"] for w in ws),
    }
    return out


def per_worm(w):
    turned = [r for r in w["reversals"] if r["turn"] is not None]
    return {
        **{k: w[k] for k in ("plate", "minutes", "tracked minutes", "length mm", "share forward", "share backward", "share paused")},
        "forward speed": q(w["forward speed"]),
        "reverse speed": q(w["reverse speed"]),
        "reversals per minute": round(w["reversal starts"] / w["tracked minutes"], 2),
        "reversal starts": w["reversal starts"],
        "reversal seconds": q([r["seconds"] for r in w["reversals"]]),
        "between reversals": q(w["between reversals"]),
        "forward bout": q(w["forward bouts"]),
        "turn": q([r["turn"] for r in turned]),
        "sharp turns per minute": round((w["omega turns"] + w["upsilon turns"]) / w["minutes"], 2),
        "omega turns": w["omega turns"],
        "upsilon turns": w["upsilon turns"],
        "censored": w["censored"],
        "reversals": w["reversals"],
    }


rng = np.random.default_rng(0)
groups = {"off food": OFF_FOOD, "on food": ON_FOOD}
split = {g: {"held": held(rs, HELD[g]), "train": sorted(set(rs) - set(held(rs, HELD[g])))} for g, rs in groups.items()}
worms = {r: worm(r) for rs in groups.values() for r in rs}
out = {
    "source": "Open Worm Movement Database, Schafer lab (Yemini et al. 2013), the 19 Zenodo records data/crawl.py reads",
    "units": "speeds in body lengths a second; times in seconds; turns in degrees; rates a minute",
    "method": {
        "modes": "the file's motion_modes: 1 forward, -1 backward, 0 paused, blank for none of them; a blank under 0.3 s of lost skeleton between two frames of one mode takes that mode",
        "tracked": "frames with a skeleton within 0.3 s; a bout touching untracked frames or either end of the film is censored, left out of durations",
        "speed": "midbody_speed over the worm's median length, in forward frames, and negated in backward frames",
        "reversal": "a run of backward frames; reversals per minute counts every run whose start was seen, over tracked minutes",
        "between reversals": "from the end of one reversal to the start of the next in one tracked stretch; films of one minute cut most of these off, so off food these run short",
        "turn": f"angle between the way the worm faced, tail to head averaged, in the {BEFORE:g} s before the reversal and {AFTER[0]:g} to {AFTER[1]:g} s after it ended; left blank when either stretch has backing up or leaves the tracked film",
        "sharp turns": "omega plus upsilon turns from the file's own event counts, over the whole film; a blank count means none",
        "spread": f"'90% over worms' redraws the worms with replacement {DRAWS} times; per worm numbers are under worms",
    },
    "split": split
    | {"rule": "per food, the records whose sha256 of the id sorts first are held out"},
    "groups": {},
    "worms": {},
}
for g, rs in groups.items():
    ws = [worms[r] for r in rs]
    rows = [per_worm(w) for w in ws]
    spread = lambda f: {"min": min(map(f, rows)), "median": round(float(np.median([f(r) for r in rows])), 3), "max": max(map(f, rows))}
    out["groups"][g] = {
        "all": pooled(ws, rng),
        "train": pooled([worms[r] for r in split[g]["train"]], rng),
        "held": pooled([worms[r] for r in split[g]["held"]], rng),
        "between worms": {
            "reversals per minute": spread(lambda r: r["reversals per minute"]),
            "sharp turns per minute": spread(lambda r: r["sharp turns per minute"]),
            "median forward speed": spread(lambda r: r["forward speed"]["p50"]),
            "length mm": spread(lambda r: r["length mm"]),
        },
    }
for r, w in worms.items():
    out["worms"][str(r)] = {"split": next(s for g in split.values() for s in ("train", "held") if r in g[s])} | per_worm(w)
(here / "moves.json").write_text(json.dumps(out, indent=1) + "\n")
for g in groups:
    a = out["groups"][g]["all"]
    print(g, {k: a[k]["value"] for k in ("forward speed", "reverse speed", "reversals per minute", "reversal seconds", "between reversals", "turn", "sharp turns per minute")})
