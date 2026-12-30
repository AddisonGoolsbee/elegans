# /// script
# requires-python = ">=3.11"
# dependencies = ["h5py", "numpy", "scipy"]
# ///
"""Measure how real worms crawl: the numbers behind BEND, PHASE and STRIDE in src/life.rs.

    uv run data/crawl.py

Downloads 12 recordings of wild-type worms off food, Schafer lab, from the Open Worm Movement Database.
"""
import pathlib, urllib.request
import h5py, numpy as np
from scipy.signal import savgol_filter

RECORDS = [1033115, 1033159, 1033177, 1033189, 1033199, 1033201, 1033229, 1033285, 1033287, 1033289, 1033297, 1033327]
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


def longest(good):
    edges = np.flatnonzero(np.diff(np.r_[0, good.astype(int), 0]))
    return max(zip(edges[::2], edges[1::2]), key=lambda r: r[1] - r[0])


rows = []
for record in RECORDS:
    with h5py.File(fetch(record)) as h:
        skeleton = h["coordinates/skeletons"][:].astype(float)
        fps = float(h["features_timeseries"].attrs["fps"])
    seen = np.flatnonzero(~np.isnan(skeleton).any((1, 2)))
    poses, lengths = zip(*(links(skeleton[i]) for i in seen))
    length, frames = np.median(lengths), np.arange(len(skeleton))
    poses = np.array(poses)
    x = np.stack([[np.interp(frames, seen, poses[:, j, a]) for j in range(LINKS + 1)] for a in (0, 1)]).transpose(2, 1, 0) / length
    near = np.array([np.abs(seen - i).min() for i in frames]) <= 0.3 * fps
    k = int(0.8 * fps)
    axis = x[:, 0] - x[:, -1]
    axis /= np.hypot(*axis.T)[:, None] + 1e-9
    center, speed = x.mean(1), np.zeros(len(x))
    speed[k:-k] = ((center[2 * k :] - center[: -2 * k]) * axis[k:-k]).sum(1) * fps / (2 * k)
    a, b = longest(near & (speed > 0.05))
    smooth = savgol_filter(x[a:b], int(fps * 0.35) // 2 * 2 + 1, 3, axis=0)
    d = smooth[:, :-1] - smooth[:, 1:]
    angle = np.unwrap(np.arctan2(d[..., 1], d[..., 0]), axis=1)
    bend = (angle[:, :-1] - angle[:, 1:]) * LINKS
    bend -= bend.mean(0)
    n, hann = len(bend), np.hanning(len(bend))[:, None]
    hz = np.fft.rfftfreq(8 * n, 1 / fps)
    power = (np.abs(np.fft.rfft(bend * hann, 8 * n, axis=0)) ** 2).sum(1) * ((hz > 0.1) & (hz < 2))
    stride = hz[power.argmax()]
    phase = np.unwrap(np.angle(np.exp(-2j * np.pi * stride * np.arange(n) / fps) @ (bend * hann)))
    rows.append((speed[a:b].mean(), stride, bend.std(0) * 2**0.5, phase - phase[11]))
    print(f"{record}  {n / fps:3.0f} s  {rows[-1][0]:.3f} lengths/s  {stride:.2f} Hz")

speed, stride, bend, phase = (np.median([r[i] for r in rows], axis=0) for i in range(4))
print(f"speed {speed:.3f} lengths/s  STRIDE {stride:.2f}")
print("BEND ", np.round(bend, 1).tolist())
print("PHASE", np.round(phase, 2).tolist())
