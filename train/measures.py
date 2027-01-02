"""What a worm does, as smooth functions of one worm's life. The same numbers train it and grade it.

A life `t` holds arrays over steps: `center` and `head` [T, 2], `angle` [T, 25], `curvature` [T, 24], `speed` [T],
and `level` [T, 302] where neurons are asked about. `s` holds what the dish and its events were for that worm:
`peak` [2] and `start` for salt, `repellent` [T, drops, 4] on the plate at each step, and `event` [2], the steps
things happened.
Each measure gives one number for one worm; `vmap` them over worms. Pass marks live in `grade.py`, not here."""
import json
from pathlib import Path
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from sim import brain
from sim.brain import DT

TAU = 2.0 * np.pi
JOINTS = 24
BEND = np.array([8.0, 10.5, 10.5, 10.2, 9.8, 9.0, 8.2, 7.7, 7.3, 7.1, 6.7, 6.7, 6.8, 7.0, 6.8, 6.6, 6.3, 6.3, 6.3, 6.3,
                 6.2, 5.9, 5.5, 5.2], np.float32)
PHASE = np.array([4.35, 3.97, 3.45, 3.02, 2.58, 2.21, 1.82, 1.45, 1.09, 0.76, 0.43, 0.0, -0.46, -0.89, -1.35, -1.78,
                  -2.15, -2.54, -2.96, -3.39, -3.84, -4.21, -4.66, -4.86], np.float32)
BACK_BEND = np.array([6.5, 7.1, 6.8, 6.4, 6.3, 6.4, 6.6, 6.6, 6.9, 6.9, 7.0, 7.0, 6.9, 6.8, 6.8, 7.1, 7.2, 7.1, 7.3,
                      7.6, 7.5, 7.6, 8.4, 6.9], np.float32)
BACK_PHASE = np.array([-3.31, -3.16, -2.89, -2.8, -2.57, -2.26, -1.84, -1.44, -1.03, -0.73, -0.37, 0.0, 0.37, 0.79,
                       1.25, 1.62, 1.93, 2.3, 2.58, 2.86, 3.17, 3.57, 3.94, 4.21], np.float32)
WAVES = {1: (BEND, PHASE), -1: (BACK_BEND, BACK_PHASE)}
# Two strides at 0.55 a second, the span `Fit` in life.rs compares.
WINDOW = int(np.float32(2.0) / np.float32(0.55) / np.float32(DT))
POWER = JOINTS * WINDOW / 2.0
STRIDE = 182
STRETCH = 3 * WINDOW
PER_MINUTE = 60.0 / TAU / (STRETCH * DT)
# Filmed worms off food, as data/moves.py measures them: the median and its 90% range over worms.
MOVES = json.loads((Path(__file__).resolve().parents[1] / "data" / "moves.json").read_text())["groups"]["off food"]["all"]


def filmed(key):
    m = MOVES[key]
    return m["value"], tuple(m["90% over worms"])


SPEED = filmed("forward speed")
BACK_SPEED = filmed("reverse speed")
REVERSALS = filmed("reversals per minute")
REVERSAL = filmed("reversal seconds")
# Only 20 reversals were filmed off food, so the longest has no range: the 90th percentile to the longest.
LONGEST = MOVES["reversal seconds"]["all"]["max"], (MOVES["reversal seconds"]["all"]["p90"], MOVES["reversal seconds"]["all"]["max"])
# Iino & Yoshida 2009: turning toward salt follows the sine of the angle to it, about 0.14 rad/s.
STEER = 0.14
THERE = 0.7
# Speeds this small barely count as moving either way.
MOVING = 0.02
# Repellent at the nose that counts as being in it, as the exam counts it.
IN = 0.2
KNOWN = [("AVB", 0.58, 0.30), ("RIB", 0.61, 0.19), ("RID", 0.47, 0.23), ("SIB", 0.53, 0.29), ("RME", 0.51, 0.29),
         ("AVA", 0.30, 0.49), ("AVE", 0.23, 0.50), ("AIB", 0.30, 0.58), ("RIM", 0.21, 0.44), ("ASG", 0.24, 0.44)]


def going(v, way):
    """How fast it moves the given way, 1 ahead or -1 back: the positive part, smoothed."""
    return MOVING * jax.nn.softplus(way * v / MOVING)


def smooth_abs(x, floor):
    return jnp.sqrt(x * x + floor * floor)


def smooth_max(x, lo):
    return lo + MOVING * jax.nn.softplus((x - lo) / MOVING)


def steps_of(t):
    return jnp.arange(t["speed"].shape[0])


def between(t, lo, hi):
    """Steps from `lo` up to `hi`, as weights."""
    k = steps_of(t)
    return ((k >= lo) & (k < hi)).astype(jnp.float32)


def mean_over(x, w):
    return (x * w).sum() / w.sum()


def trailing(x):
    """Sums over the window ending at each step, for steps from WINDOW - 1 on."""
    c = jnp.cumsum(x, 0)
    return c[WINDOW - 1 :] - jnp.concatenate([jnp.zeros_like(c[:1]), c[:-WINDOW]])


def facing(t):
    return t["angle"].mean(-1)


def facing_over(t, lo, hi):
    return mean_over(facing(t), between(t, lo, hi))


# Gait. The crawl of the window ending at each step is fitted to the filmed one, free to start anywhere in the
# stride, as `Fit` does, and counts as much as the worm really moved that way over the window.
def fit(t, way):
    """Per step from WINDOW - 1 on: the window's likeness to the filmed wave (1 exact, 0 lying still), each
    joint's miss (0 exact, 1 not bending), and how much the window moved that way."""
    bend, phase = WAVES[way]
    x = t["curvature"] / bend
    turn = TAU * 2.0 * (steps_of(t) % WINDOW) / WINDOW
    c, s = jnp.cos(turn)[:, None], jnp.sin(turn)[:, None]
    total, square, cos, sin = trailing(x), trailing(x * x), trailing(x * c), trailing(x * s)
    X = (cos * np.cos(phase) - sin * np.sin(phase)).sum(-1)
    Y = (cos * np.sin(phase) + sin * np.cos(phase)).sum(-1)
    spread = square - total * total / WINDOW
    shape = (2.0 * jnp.sqrt(X * X + Y * Y + 1e-6) - spread.sum(-1)) / POWER
    start = jnp.arctan2(-Y, X)[:, None] + phase
    miss = 1.0 + (spread - 2.0 * (cos * jnp.cos(start) - sin * jnp.sin(start))) / (0.5 * WINDOW)
    weight = (trailing(going(t["speed"], way)) / WINDOW) ** 2
    return shape, miss, weight


def pad(x, t):
    return jnp.concatenate([jnp.zeros((t["speed"].shape[0] - x.shape[0],) + x.shape[1:]), x])


def gait_step(t, way):
    shape, _, weight = fit(t, way)
    return pad(shape * weight, t)


def gait(t, way, start=0):
    shape, _, weight = fit(t, way)
    w = weight * (jnp.arange(shape.shape[0]) + WINDOW - 1 >= start)
    return mean_over(shape, w)


def joints(t, way, start=0):
    """Minus the mean square of each joint's miss, as `likeness` gives it."""
    _, miss, weight = fit(t, way)
    w = (weight * (jnp.arange(miss.shape[0]) + WINDOW - 1 >= start))[:, None]
    m = (miss * w).sum(0) / w.sum()
    return -(m * m).mean()


def speed(t, start=0):
    """Mean headward speed, body lengths a second."""
    return mean_over(t["speed"], between(t, start, t["speed"].shape[0]))


def drift(t, start=0):
    """Degrees a second its heading moved from a stride after `start` to the last stride."""
    end = t["speed"].shape[0]
    turned = facing_over(t, end - STRIDE, end) - facing_over(t, start, start + STRIDE)
    return jnp.degrees(turned) / ((end - STRIDE - start) * DT)


def wander_step(t):
    """Price of turning at each step from STRETCH on: turns a minute over the last stretch, square at first."""
    f = facing(t)
    turns = (f[STRETCH:] - f[:-STRETCH]) * PER_MINUTE
    return pad(jnp.sqrt(turns * turns + 1.0) - 1.0, t)


def wander(t):
    return wander_step(t)[STRETCH:].mean()


# Salt.
def far(t, s):
    """Distance to the nearest peak, where `peak` is [2] or [peaks, 2]."""
    d = t["head"][:, None] - s["peak"].reshape(-1, 2)
    return jnp.sqrt((d * d).sum(-1) + 1e-6).min(-1)


def salt_step(t, s):
    """Distance to the peak as a share of where it started."""
    return far(t, s) / s["start"]


def salt(t, s):
    return salt_step(t, s).mean()


def closest(t, s):
    """Closest its nose came to the peak, mm."""
    return far(t, s).min()


def stay(t, s):
    """Mean distance to the peak over the last 30 s, mm."""
    n = t["speed"].shape[0]
    return mean_over(far(t, s), between(t, n - 3000, n))


def steer_step(t, s):
    """Price of each window's turn next to what the measured law asks, 0 to 1, weighted by how much of the
    window it crawled ahead and by how far the salt still is."""
    assert s["peak"].shape == (2,), "steering follows one peak"
    f = facing(t)
    c = t["center"]
    d = s["peak"] - c[:-WINDOW]
    dist2 = (d * d).sum(-1) + 1e-6
    fa = f[:-WINDOW]
    wanted = STEER * WINDOW * DT * (jnp.cos(fa) * d[:, 1] - jnp.sin(fa) * d[:, 0]) / jnp.sqrt(dist2)
    x = f[WINDOW:] - fa - wanted
    ahead = trailing(going(t["speed"], 1))[1:] / WINDOW / SPEED[0]
    weight = ahead ** 2 * dist2 / (dist2 + THERE * THERE)
    return pad(weight * x * x / (1.0 + x * x), t), pad(weight, t)


def steer(t, s):
    price, weight = steer_step(t, s)
    return price.sum() / weight.sum()


# Repellent on the plate.
def repellent_step(t, s):
    """Repellent at the nose."""
    r = s["repellent"]
    d = t["head"][:, None] - r[..., :2]
    return (r[..., 2] * jnp.exp(-(d * d).sum(-1) * r[..., 3])).sum(-1)


def dose(t, s):
    """Repellent at the nose summed over time, per minute."""
    return repellent_step(t, s).mean() * 60.0


def inside(t, s):
    met = repellent_step(t, s)
    return jax.nn.sigmoid((met - IN) / 0.02)


def run_lengths(share):
    """Seconds each stretch has lasted so far, where `share` says how much each step belongs to one."""
    def one(run, x):
        run = x * (run + DT)
        return run, run
    return jax.lax.scan(one, jnp.zeros(()), share)[1]


def longest_in(t, s):
    """Longest stretch with its nose in repellent, s."""
    return run_lengths(inside(t, s)).max()


def away(t):
    """How far it ended up from where it started, mm."""
    d = t["center"][-1] - t["center"][0]
    return jnp.sqrt((d * d).sum() + 1e-6)


# Answers to something that happened at step `s["event"][0]`.
def backed(t, s, seconds=6.0):
    """Millimeters it backed up over the seconds after."""
    e = s["event"][0]
    return (going(t["speed"], -1) * between(t, e, e + int(seconds / DT))).sum() * DT


def turned(t, s, seconds=10.0):
    """Degrees its heading moved from the stride before to a stride that starts `seconds` after."""
    e = s["event"][0]
    later = e + int(seconds / DT)
    return jnp.degrees(facing_over(t, later, later + STRIDE) - facing_over(t, e - STRIDE, e))


def turn(t, s, seconds=10.0):
    return smooth_abs(turned(t, s, seconds), 1.0)


def quicken(t, s):
    """Speed over the second after a touch next to the 4 s before, as the exam takes it."""
    e = s["event"][0]
    before = mean_over(t["speed"], between(t, e - 400, e))
    after = mean_over(t["speed"], between(t, e + 50, e + 150))
    return 1.0 + (after - before) / smooth_max(before, 0.2)


def held_back(t, s):
    """Mean speed while repellent stays on the nose only, from 3 s after it came."""
    return mean_over(t["speed"], between(t, s["event"][0] + 300, s["event"][1]))


def held_ahead(t, s):
    """Mean speed from 5 s to 11 s after it reached the tail too."""
    e = s["event"][1]
    return mean_over(t["speed"], between(t, e + 500, e + 1100))


# Reversals, found softly: each step is as much backing up as its speed over the last quarter second says, and
# a reversal counts as much as it lasted over half a second, as the exam counts them. A worm lying still flickers
# around zero speed, and this keeps that from counting.
QUARTER = 25
BACKING = 0.005
LEAST = 0.5


def backing(t):
    c = jnp.cumsum(t["speed"])
    v = (c[QUARTER:] - c[:-QUARTER]) / QUARTER
    return jax.nn.sigmoid(-v / BACKING)


def reversal_ends(t):
    """How much each step ends a reversal, and how long that reversal had lasted."""
    b = backing(t)
    run = run_lengths(b)[:-1]
    return jax.nn.relu(b[:-1] - b[1:]) * jax.nn.sigmoid((run - LEAST) / 0.1), run


def reversal(t):
    """Mean length of reversals, s."""
    ends, run = reversal_ends(t)
    return (ends * run).sum() / (ends.sum() + 1e-6)


def reversal_rate(t):
    """Reversals a minute."""
    return reversal_ends(t)[0].sum() / (t["speed"].shape[0] * DT / 60.0)


def longest_reversal(t):
    return run_lengths(backing(t)).max()


def back_speed(t):
    """Mean speed while backing up, body lengths a second."""
    return mean_over(-t["speed"][QUARTER:], backing(t))


# Neurons.
class Cells(NamedTuple):
    known: np.ndarray
    touch: np.ndarray


def cells_of(a: brain.Anatomy):
    """Mean over each `KNOWN` class as a [302, 10] matrix, and the touch neurons."""
    m = np.zeros((brain.NEURONS, len(KNOWN)), np.float32)
    for c, (name, _, _) in enumerate(KNOWN):
        members = [i for i, n in enumerate(a.neurons) if n["class"] == name]
        m[members, c] = 1.0 / len(members)
    touch = a.sense_i[np.isin(a.sense_s, [brain.S["FrontTouch"], brain.S["BackTouch"]])]
    return Cells(m, touch)


def known_sums(t, cells, start=0):
    """Each known class's output summed while moving ahead and while backing up, weighted by speed that way,
    and the weights: [2, 10] and [2]."""
    fire = brain.release(t["level"]) @ cells.known
    w = jnp.stack([going(t["speed"], 1), going(t["speed"], -1)]) * between(t, start, t["speed"].shape[0])
    return w @ fire, w.sum(-1)


def known_levels(sums, weights):
    return sums / weights[:, None]


def alike(levels):
    """Each class's difference between ahead and reverse as a share of the recorded one, 1 exact, overshooting
    costing as much as falling short."""
    real = np.array([k[1] - k[2] for k in KNOWN], np.float32)
    return 1.0 - smooth_abs((levels[0] - levels[1]) / real - 1.0, 0.01)


def known(t, cells, start=0):
    return alike(known_levels(*known_sums(t, cells, start))).mean()


def touch_rest(t, cells):
    """Mean output of the busiest touch neuron."""
    return brain.release(t["level"][:, cells.touch]).mean(0).max()


# Mutants.
MUTANTS = [("no dopamine", ["dopamine"]), ("no serotonin", ["serotonin"]), ("neither", ["dopamine", "serotonin"])]


def amine_genes(a: brain.Anatomy, amines):
    d = json.loads((Path(__file__).resolve().parents[1] / "data" / "brain.json").read_text())
    return np.array([a.at["amine"] + k for k, x in enumerate(d["amines"]) if x["amine"] in amines])


def without(a, genes, amines):
    return genes.at[amine_genes(a, amines)].set(-jnp.inf)


def kept(v, wild):
    """1 when a mutant crawls as fast as the worm it came from."""
    return 1.0 - smooth_abs(v / wild - 1.0, 0.01)


class Measure(NamedTuple):
    """`of(t, s, cells)` for one worm. `real` is what real worms do, or None where `better` says which way is
    better. `step` gives the same per step where the measure is a sum over steps."""
    of: Callable
    unit: str
    real: float | None
    better: int
    scale: float
    step: Callable = None
    spread: tuple = None


MEASURES = {
    "gait ahead": Measure(lambda t, s, c: gait(t, 1, 1000), "", 1.0, 1, 0.2, lambda t, s: gait_step(t, 1)),
    "joints ahead": Measure(lambda t, s, c: joints(t, 1, 1000), "", 0.0, 1, 0.05),
    "gait back": Measure(lambda t, s, c: gait(t, -1), "", 1.0, 1, 0.2, lambda t, s: gait_step(t, -1)),
    "joints back": Measure(lambda t, s, c: joints(t, -1), "", 0.0, 1, 0.05),
    "speed": Measure(lambda t, s, c: speed(t, 1000), "bl/s", SPEED[0], 0, 0.05, spread=SPEED[1]),
    "back speed": Measure(lambda t, s, c: back_speed(t), "bl/s", BACK_SPEED[0], 0, 0.05, spread=BACK_SPEED[1]),
    "drift": Measure(lambda t, s, c: drift(t, 1000), "deg/s", 0.0, 0, 1.0),
    "wander": Measure(lambda t, s, c: wander(t), "", None, -1, 1.0, lambda t, s: wander_step(t)),
    "salt": Measure(lambda t, s, c: salt(t, s), "", None, -1, 0.5, salt_step),
    "closest": Measure(lambda t, s, c: closest(t, s), "mm", None, -1, 1.0),
    "stay": Measure(lambda t, s, c: stay(t, s), "mm", None, -1, 2.0),
    "steer": Measure(lambda t, s, c: steer(t, s), "", None, -1, 0.2, lambda t, s: steer_step(t, s)[0]),
    "dose": Measure(lambda t, s, c: dose(t, s), "/min", None, -1, 10.0, repellent_step),
    "longest in": Measure(lambda t, s, c: longest_in(t, s), "s", None, -1, 5.0),
    "away": Measure(lambda t, s, c: away(t), "mm", None, 1, 2.0),
    "backed": Measure(lambda t, s, c: backed(t, s), "mm", None, 1, 0.2),
    "turn": Measure(lambda t, s, c: turn(t, s), "deg", None, 1, 45.0),
    "turned": Measure(lambda t, s, c: turned(t, s, 6.0), "deg", 0.0, 0, 20.0),
    "quicken": Measure(lambda t, s, c: quicken(t, s), "", 1.22, 0, 0.2),
    "held back": Measure(lambda t, s, c: held_back(t, s), "bl/s", None, -1, 0.1),
    "held ahead": Measure(lambda t, s, c: held_ahead(t, s), "bl/s", None, 1, 0.1),
    "reversal": Measure(lambda t, s, c: reversal(t), "s", REVERSAL[0], 0, 1.0, spread=REVERSAL[1]),
    "reversals a minute": Measure(lambda t, s, c: reversal_rate(t), "", REVERSALS[0], 0, 1.0, spread=REVERSALS[1]),
    "longest reversal": Measure(lambda t, s, c: longest_reversal(t), "s", LONGEST[0], 0, 2.0, spread=LONGEST[1]),
    "known": Measure(lambda t, s, c: known(t, c, 1000), "", 1.0, 1, 0.5),
    "touch rest": Measure(lambda t, s, c: touch_rest(t, c), "", None, -1, 0.2),
}


def price(name, value):
    """What a value costs in training, smooth and with no pass marks: the square of the miss where real worms
    set a target, otherwise minus the value the better way."""
    m = MEASURES[name]
    if m.real is None:
        return -m.better * value / m.scale
    return ((value - m.real) / m.scale) ** 2
