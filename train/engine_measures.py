"""The measures on lives the engine runs: what each worm met, read from `life.facts`, and each measure with its
slopes along the kept parts, ready for `life.back`.

    life = engine.Life(genes, seeds, 40.0, keep=list(PARTS))
    value, wants = slopes("backed", life)
    genes_slope = life.back(wants)

Each measure is only taken on the worms whose dish has what it reads: `WHO` says which. `live` runs the dishes
`situations.make` builds, where every worm takes every measure of its kind: `take` them with `make`'s `info`."""
import jax
import jax.numpy as jnp
import numpy as np

import engine
import measures as M
import situations as S
from sim import brain

PARTS = ("center", "head", "angle", "curvature", "speed", "level")
# `Task` in life.rs.
BARE, SALT, DROP, TAIL, BOTH, FADE, FRONT, REAR, RAIN, BEHIND = range(10)
CELLS = M.cells_of(brain.Anatomy())
AFTER = int(10.0 / brain.DT) + M.STRIDE

WHO = {
    "salt": "seeks", "closest": "seeks", "stay": "seeks", "steer": "seeks",
    "backed": "met", "turn": "met", "turned": "rear", "quicken": "rear",
    "held back": "tail", "held ahead": "tail",
    "dose": "plate", "longest in": "plate",
}


def first(events, worms, steps, kinds):
    """Step of each worm's first event of those kinds, or the number of steps where it has none."""
    out = np.full(worms, steps, np.int32)
    for w, k, e in events[np.isin(events[:, 2], [engine.EVENTS.index(n) for n in kinds])][::-1]:
        out[w] = k
    return out


def info(facts):
    """What each worm met, as the measures read it."""
    n, steps = facts["drip"].shape[:2]
    plate = facts.get("repellent", np.tile(np.array([0, 0, 0, 1], np.float32), (n, steps, 1, 1)))
    events = facts["events"]
    return dict(peak=np.asarray(facts["salt"], np.float32), start=np.asarray(facts["start"], np.float32),
                repellent=np.asarray(plate, np.float32),
                event=np.stack([first(events, n, steps, ["nose drop", "front touch", "rear touch", "fade"]),
                                first(events, n, steps, ["tail drop"])], 1))


def worms(name, facts, steps):
    """The worms a measure is taken on."""
    task, s = facts["task"].astype(int), info(facts)
    e = s["event"]
    met = (e[:, 0] >= M.STRIDE) & (e[:, 0] + AFTER < steps)
    who = WHO.get(name, "all")
    pick = {
        "all": np.ones(len(task), bool),
        "seeks": np.isin(task, [SALT, BOTH, BEHIND]),
        "met": met & np.isin(task, [DROP, BOTH, FADE, FRONT]),
        "rear": met & (task == REAR),
        "tail": (task == TAIL) & (e[:, 1] > e[:, 0] + 400) & (e[:, 1] < steps - 1100),
        "plate": np.isin(task, [RAIN, BEHIND]),
    }[who]
    return np.nonzero(pick)[0]


def slopes(name, life):
    """A measure's mean over the worms it is taken on, and its slopes along the kept parts, all worms' rows, zero
    for the others."""
    return take(name, life.trajectory, info(life.facts), worms(name, life.facts, life.facts["drip"].shape[1]))


def take(name, t, s, rows=None):
    """A measure's mean over `rows` of a life, all of them if left out, and its slopes along each part of `t`."""
    rows = np.arange(len(next(iter(t.values())))) if rows is None else rows
    if rows.size == 0:
        return None, {p: np.zeros_like(t[p]) for p in t}
    s = jax.tree.map(lambda a: jnp.asarray(np.asarray(a)[rows]), s)
    of = M.MEASURES[name].of
    value, grad = jax.value_and_grad(lambda tr: jax.vmap(lambda x, y: of(x, y, CELLS))(tr, s).mean())(
        {p: jnp.asarray(t[p][rows]) for p in t})
    wants = {}
    for p in t:
        full = np.zeros_like(t[p])
        full[rows] = np.asarray(grad[p])
        wants[p] = full
    return float(value), wants


def live(genes, dish, heading, noise, schedule, keep, chunk=100):
    """An engine life in dishes `situations.make` built, from its `rollout` arguments."""
    assert np.all(np.asarray(dish["wall"]) == S.PLATE), "the engine's plate is always 26 mm across"
    f = lambda a: np.ascontiguousarray(np.asarray(a, np.float32))
    salt = f(dish["salt"])
    salt = salt[:, None] if salt.ndim == 2 else salt
    return engine.Life.given(f(genes), f(dish["drag"]), salt, f(heading), np.asarray(noise, np.uint32),
                             f(schedule["salt_base"]), f(schedule["drip"]), f(schedule["poke"]),
                             f(schedule["repellent"]), list(keep), chunk=chunk)
