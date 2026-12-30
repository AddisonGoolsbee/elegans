# /// script
# requires-python = ">=3.11"
# dependencies = ["h5py", "numpy", "scipy"]
# ///
"""Measure how real worms crawl: the numbers behind BEND, PHASE, STRIDE, BACK_BEND and BACK_PHASE in src/life.rs.

    uv run data/crawl.py

Downloads 12 recordings of wild-type worms off food, and 7 on food for more reversals, Schafer lab, from the
Open Worm Movement Database.
"""
import pathlib, urllib.request
import h5py, numpy as np
from scipy.signal import savgol_filter

RECORDS = [1033115, 1033159, 1033177, 1033189, 1033199, 1033201, 1033229, 1033285, 1033287, 1033289, 1033297, 1033327]
ON_FOOD = [1006510, 1011911, 1015707, 1022012, 1022224, 1031737, 1033474]
LINKS = 25
raw = pathlib.Path(__file__).parent / "raw" / "crawl"
raw.mkdir(parents=True, exist_ok=True)


def fetch(record):
    path = raw / f"{record}.hdf5"
    if not path.exists():
        import json

        with urllib.request.urlopen(f"https://zenodo.org/api/records/{record}", timeout=60) as r:
            files = json.load(r)["files"]
        [url] = [f["links"]["self"] for f in files if f["key"].endswith("_features.hdf5")]
        urllib.request.urlretrieve(url, path)
    return path


def links(p):
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    s = np.linspace(0, d[-1], LINKS + 1)
    return np.c_[np.interp(s, d, p[:, 0]), np.interp(s, d, p[:, 1])], d[-1]


def worm(record):
    """Poses in body lengths, one per frame with short gaps filled, and which frames to trust."""
    with h5py.File(fetch(record)) as h:
        skeleton = h["coordinates/skeletons"][:].astype(float)
        fps = float(h["features_timeseries"].attrs["fps"])
    seen, frames = np.flatnonzero(~np.isnan(skeleton).any((1, 2))), np.arange(len(skeleton))
    poses, lengths = zip(*(links(skeleton[i]) for i in seen))
    poses = np.array(poses)
    x = np.stack([[np.interp(frames, seen, poses[:, j, a]) for j in range(LINKS + 1)] for a in (0, 1)]).transpose(2, 1, 0)
    after = np.searchsorted(seen, frames).clip(1, len(seen) - 1)
    gap = np.minimum(abs(seen[after] - frames), abs(seen[after - 1] - frames))
    return x / np.median(lengths), gap <= 0.3 * fps, fps


def speeds(x, fps, half):
    k = int(half * fps)
    axis = x[:, 0] - x[:, -1]
    axis /= np.hypot(*axis.T)[:, None] + 1e-9
    center, v = x.mean(1), np.zeros(len(x))
    v[k:-k] = ((center[2 * k :] - center[: -2 * k]) * axis[k:-k]).sum(1) * fps / (2 * k)
    return v


def runs(good):
    edges = np.flatnonzero(np.diff(np.r_[0, good.astype(int), 0]))
    return list(zip(edges[::2], edges[1::2]))


def wave(x, fps):
    """Strides per second, and how far each joint bends and when."""
    smooth = savgol_filter(x, int(fps * 0.35) // 2 * 2 + 1, 3, axis=0)
    d = smooth[:, :-1] - smooth[:, 1:]
    angle = np.unwrap(np.arctan2(d[..., 1], d[..., 0]), axis=1)
    bend = (angle[:, :-1] - angle[:, 1:]) * LINKS
    bend -= bend.mean(0)
    hann = np.hanning(len(bend))[:, None] if len(bend) > 10 * fps else 1
    t, hz = np.arange(len(bend)) / fps, np.linspace(0.15, 1.5, 541)
    stride = hz[np.argmax([(abs(np.exp(-2j * np.pi * f * t) @ (bend * hann)) ** 2).sum() for f in hz])]
    phase = np.unwrap(np.angle(np.exp(-2j * np.pi * stride * t) @ (bend * hann)))
    return stride, bend.std(0) * 2**0.5, phase - phase[11]


def show(name, rows):
    speed, stride, bend, phase = (np.median([r[i] for r in rows], axis=0) for i in range(4))
    print(f"{name}: speed {speed:.3f} lengths/s, {stride:.2f} strides/s")
    print("  bend ", np.round(bend, 1).tolist())
    print("  phase", np.round(phase, 2).tolist())


ahead, back, backed = [], [], set()
for record in RECORDS + ON_FOOD:
    x, near, fps = worm(record)
    if record in RECORDS:
        v = speeds(x, fps, 0.8)
        a, b = max(runs(near & (v > 0.05)), key=lambda r: r[1] - r[0])
        ahead.append((v[a:b].mean(), *wave(x[a:b], fps)))
    v = speeds(x, fps, 0.4)
    for a, b in runs(near & (v < -0.06)):
        if (b - a) / fps >= 2.5:
            back.append((v[a:b].mean(), *wave(x[a:b], fps)))
            backed.add(record)
show(f"longest forward run of {len(ahead)} worms off food", ahead)
show(f"{len(back)} reversals over 2.5 s by {len(backed)} worms", back)
