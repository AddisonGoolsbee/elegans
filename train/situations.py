"""Dishes and what happens in them, by kind, in the form `sim.worm.rollout` takes. Values come from `lesson()` in
src/life.rs and from src/exam.rs. Training may use the trained kinds only; the others are kept for grading."""
from typing import Callable, NamedTuple

import jax.numpy as jnp
import numpy as np

from sim import brain
from sim.brain import DT

AGAR = (3.2, 128.0)
PLATE = 26.0
BASE = 5.0
STRIDE = 182
# Steps until a drop, touch or fade, when the gait has settled, and how long a life of that kind is.
SETTLED = 1500
SHORT = 4000
# The same for a quick life to take slopes on.
QUICK = 1800
QUICK_EVENT = 300


def puddle(since):
    """Repellent left on a worm some seconds after a drop fell on all of it, as in life.rs."""
    out = 0.23 * np.maximum(since - 2.5, 0.0)
    return np.exp(-out * out / 0.98)


class Dish:
    """n worms' dishes and schedules, filled in by a kind."""

    def __init__(self, n, steps, rng):
        self.n, self.steps, self.rng = n, steps, rng
        self.drag = np.tile(np.array(AGAR, np.float32), (n, 1))
        self.salt = np.tile(np.array([0, 0, 0, 1], np.float32), (n, 1))
        self.repellent = np.tile(np.array([0, 0, 0, 1], np.float32), (n, steps, 1, 1))
        self.heading = rng.uniform(0, 2 * np.pi, n).astype(np.float32)
        self.salt_base = np.full((n, steps), BASE, np.float32)
        self.drip = np.zeros((n, steps, 2), np.float32)
        self.poke = np.zeros((n, steps, 2), np.float32)
        self.event = np.zeros((n, 2), np.int32)
        self.start = np.ones(n, np.float32)
        self.k = np.arange(steps)[None, :]

    def u(self, lo, hi):
        return self.rng.uniform(lo, hi, self.n).astype(np.float32)

    def log_u(self, lo, hi):
        return np.exp(self.u(np.log(lo), np.log(hi)))

    def when(self, quick):
        """Step of the event for each worm, spread over a stride so it lands all over it."""
        at = (QUICK_EVENT if quick else SETTLED) + self.rng.integers(0, STRIDE, self.n)
        self.event[:, 0] = at
        return at

    def grip(self, lo=-1.0, hi=1.6):
        """Plates differ: wetter or drier, softer or firmer."""
        grip = np.exp(self.u(lo, hi))
        self.drag[:, 0] *= grip
        self.drag[:, 1] *= grip * self.u(0.75, 1.25)

    def put_salt(self, far, toward, sigma, peak, base):
        self.salt[:, 0], self.salt[:, 1] = far * np.cos(toward), far * np.sin(toward)
        self.salt[:, 2], self.salt[:, 3] = peak, 1.0 / (2.0 * sigma * sigma)
        self.salt_base[:] = base[:, None]
        self.start[:] = np.maximum(far, 2.0)

    def ahead(self, far, aside=0.0):
        """Points `far` ahead of each worm and `aside` to its left."""
        c, s = np.cos(self.heading), np.sin(self.heading)
        return far * c - aside * s, far * s + aside * c

    def put_repellent(self, x, y, at=None):
        """A patch, peak 1 and 1 mm across as in the exam, on the plate from step `at` of each worm, or from the start."""
        on = np.ones((self.n, self.steps), bool) if at is None else self.k >= at[:, None]
        r = self.repellent[:, :, 0]
        r[..., 0], r[..., 1], r[..., 2] = np.where(on, x[:, None], 0), np.where(on, y[:, None], 0), on

    def during(self, at, long):
        return ((self.k >= at[:, None]) & (self.k < (at + long)[:, None])).astype(np.float32)

    def fade(self, at, base, rate):
        """Background salt falls at `rate` a second for 4 s from `at`, then holds, as in the exam."""
        self.salt_base[:] = base[:, None] * np.exp(-rate[:, None] * np.clip(self.k - at[:, None], 0, 400) * DT)

    def rollout_args(self, seed):
        f = lambda a: jnp.asarray(a)
        dish = dict(drag=f(self.drag), wall=jnp.full(self.n, PLATE), salt=f(self.salt),
                    lawn=jnp.tile(jnp.array([0.0, 0.0, 1.0, 0.0]), (self.n, 1)),
                    warmth=jnp.tile(jnp.array([20.0, 0.0, 0.0]), (self.n, 1)), salt_base0=f(self.salt_base[:, 0]))
        schedule = dict(salt_base=f(self.salt_base), drip=f(self.drip), poke=f(self.poke), repellent=f(self.repellent))
        info = dict(peak=f(self.salt[..., :2]), start=f(self.start), repellent=f(self.repellent), event=f(self.event))
        return dish, f(self.heading), jnp.asarray(brain.seeds(seed, self.n)), schedule, info


def bare(d, quick):
    d.grip()


def salt(d, quick):
    d.grip()
    sigma = d.u(1.0, 3.5)
    far = np.minimum(sigma * d.u(0.8, 2.6), 9.0)
    # Some start at the salt, to learn to stay.
    far = np.where(d.u(0, 1) < 0.5, d.u(0.2, 1.5), far)
    d.put_salt(far, d.heading + d.u(0, 2 * np.pi), sigma, d.u(10, 100), d.log_u(1, 50))


def patch(d, quick):
    d.grip()
    d.put_repellent(*d.ahead(np.full(d.n, 4.0), d.u(-0.75, 0.75)))


def drop(d, quick):
    d.grip()
    at, strong = d.when(quick), d.log_u(0.03, 1.0)
    long = np.where(d.u(0, 1) < 0.3, d.steps, d.log_u(50, 600).astype(int))
    d.drip[:, :, 0] = strong[:, None] * d.during(at, long)


def soaked(d, quick):
    """Repellent on all of it at once, gone from the nose as it crawls out, reaching the tail later."""
    d.grip()
    at, strong, behind = d.when(quick), d.log_u(0.03, 1.0), d.u(0.5, 1.2)
    since = (d.k - at[:, None]) * DT
    d.drip[:, :, 0] = np.where(since >= 0, strong[:, None] * puddle(since), 0.0)
    d.drip[:, :, 1] = np.where(since >= 0, (strong * behind)[:, None] * puddle(since - 4.0), 0.0)


def tail(d, quick):
    """Repellent stays on the nose, then reaches the tail. Real worms then stop backing up (Hilliard et al. 2002)."""
    d.grip()
    nose = 200 if quick else 1000
    late = 400 if quick else d.rng.integers(700, 1500, d.n)
    d.event[:, 0], d.event[:, 1] = nose, nose + late
    strong, rear = d.u(0.3, 1.0), d.u(0.2, 1.0)
    d.drip[:, :, 0] = strong[:, None] * (d.k >= d.event[:, :1])
    d.drip[:, :, 1] = rear[:, None] * (d.k >= d.event[:, 1:])


def fade(d, quick):
    d.grip()
    d.fade(d.when(quick), d.log_u(5, 50), d.log_u(0.03, 0.6))


def touch(d, quick, side, long):
    d.grip()
    d.poke[:, :, side] = d.during(d.when(quick), long)


def front(d, quick):
    touch(d, quick, 0, d.u(15, 80).astype(int))


def rear(d, quick):
    touch(d, quick, 1, d.log_u(20, 450).astype(int))


def behind(d, quick):
    """Salt 5 mm off with a patch of repellent halfway, as in the exam."""
    toward = d.heading + d.u(-0.75, 0.75)
    d.put_salt(np.full(d.n, 5.0, np.float32), toward, np.full(d.n, 2.5), np.full(d.n, 60.0), np.full(d.n, BASE))
    d.put_repellent(2.5 * np.cos(toward), 2.5 * np.sin(toward))


def side_drop(d, quick, twin=None):
    """A drop on the middle of its body from one side, 0.3 mm off, landing where a twin without it had got to."""
    side = np.where(d.u(0, 1) < 0.5, -0.3, 0.3)
    at = d.when(quick)
    if twin is None:
        return
    rows = np.arange(d.n)
    mid, head = np.asarray(twin["center"])[rows, at], np.asarray(twin["head"])[rows, at]
    along = (head - mid) / np.linalg.norm(head - mid, axis=-1, keepdims=True)
    d.put_repellent(mid[:, 0] - side * along[:, 1], mid[:, 1] + side * along[:, 0], at)


def two_salts(d, quick):
    """Two drops of salt 4.5 mm off, one about ahead and one about behind. Every trained dish has one."""
    toward = d.heading + d.u(-0.75, 0.75)
    one = np.stack([4.5 * np.cos(toward), 4.5 * np.sin(toward), np.full(d.n, 60.0), np.full(d.n, 1 / 12.5)], -1)
    back = toward + np.pi + d.u(-0.5, 0.5)
    two = np.stack([4.5 * np.cos(back), 4.5 * np.sin(back), np.full(d.n, 60.0), np.full(d.n, 1 / 12.5)], -1)
    d.salt = np.stack([one, two], 1).astype(np.float32)
    d.start[:] = 4.5


def long_salt(d, quick):
    """Five minutes by a narrow drop of salt 1.95 mm away, as the exam's narrow drop."""
    toward = d.heading + d.u(-1.5, 1.5)
    d.put_salt(np.full(d.n, 1.95, np.float32), toward, np.full(d.n, 1.5), np.full(d.n, 60.0), np.full(d.n, BASE))


def grippy(d, quick):
    """Salt 5 mm off on a plate twice as grippy as the grippiest trained on."""
    d.drag *= np.float32(np.exp(1.6) * 2.0)
    toward = d.heading + d.u(-0.75, 0.75)
    d.put_salt(np.full(d.n, 5.0, np.float32), toward, np.full(d.n, 2.5), np.full(d.n, 60.0), np.full(d.n, BASE))


def slow_fade(d, quick):
    """Salt fading 1% a second, slower than any trained on."""
    d.fade(d.when(quick), np.full(d.n, 30.0, np.float32), np.full(d.n, 0.01, np.float32))


def brief_touch(d, quick):
    """A touch in front for 0.1 s, shorter than any trained on."""
    d.poke[:, :, 0] = d.during(d.when(quick), np.full(d.n, 10))


class Kind(NamedTuple):
    make: Callable
    steps: int
    trained: bool
    measures: tuple
    twin: bool = False


GAIT = ("gait ahead", "joints ahead", "gait back", "joints back")
FLEE = ("backed", "turn")
SEEK = ("salt", "closest", "stay", "steer", "reversal", "reversals a minute", "longest reversal")
KINDS = {
    "bare": Kind(bare, SHORT, True, GAIT[:2] + ("speed", "back speed", "drift", "wander", "reversal", "longest reversal", "touch rest")),
    "salt": Kind(salt, 12000, True, SEEK + ("gait ahead",)),
    "patch": Kind(patch, SHORT, True, ("dose", "longest in", "away", "gait ahead")),
    "drop": Kind(drop, SHORT, True, FLEE + ("gait back", "back speed", "known")),
    "soaked": Kind(soaked, SHORT, True, FLEE),
    "tail": Kind(tail, SHORT, True, ("held back", "held ahead", "gait back", "joints back", "back speed", "known")),
    "fade": Kind(fade, SHORT, True, FLEE + ("known",)),
    "front": Kind(front, SHORT, True, FLEE + ("known",)),
    "rear": Kind(rear, SHORT, True, ("quicken", "turned")),
    "behind": Kind(behind, 12000, True, SEEK + ("dose", "longest in")),
    "two salts": Kind(two_salts, 12000, False, ("salt", "closest", "stay")),
    "side drop": Kind(side_drop, SHORT, False, FLEE + ("dose", "longest in", "away"), twin=True),
    "long salt": Kind(long_salt, 30000, False, SEEK),
    "grippy": Kind(grippy, 12000, False, ("salt", "closest", "stay", "gait ahead", "speed")),
    "slow fade": Kind(slow_fade, SHORT, False, FLEE),
    "brief touch": Kind(brief_touch, SHORT, False, FLEE),
}
# Kinds whose neurons are read, and where they are pooled into one reading as the exam pools them.
NEURONS = ("drop", "fade", "front", "tail")


def keep(name, quick=False):
    parts = ("center", "head", "angle", "curvature", "speed")
    k = KINDS[name]
    reads = any(m in k.measures for m in ("known", "touch rest"))
    return parts + ("level",) if reads and (quick or k.steps <= SHORT) else parts


def make(name, n, seed, quick=False, twin=None):
    """`rollout`'s dish, heading, noise and schedule for n worms of a kind, and what each met: `info`. Kinds with
    `twin` place things by where the worm is: make them once, live them, and make them again with that life."""
    k = KINDS[name]
    d = Dish(n, QUICK if quick else k.steps, np.random.default_rng(seed))
    k.make(d, quick, twin) if k.twin else k.make(d, quick)
    return d.rollout_args(seed)
