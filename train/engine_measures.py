"""The measures on lives the engine runs: what each worm met, read from `life.facts`, and each measure with its
slopes along the kept parts, ready for `life.back`.

    life = engine.Life(genes, seeds, 40.0, keep=list(PARTS))
    value, wants = slopes("backed", life)
    genes_slope = life.back(wants)

Each measure is only taken on the worms whose dish has what it reads: `WHO` says which. The engine does not hand
out the repellent on the plate, so `dose` and `longest in` can't be taken on its lives yet."""
import jax
import jax.numpy as jnp
import numpy as np

import measures as M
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
    "dose": None, "longest in": None,
}


def onset(x):
    """First step each worm's row is on, or the number of steps where it never is."""
    on = x > 0
    return np.where(on.any(1), on.argmax(1), x.shape[1])


def info(facts):
    """What each worm met, as the measures read it."""
    drip, poke, salt = facts["drip"], facts["poke"], facts["salt_base"]
    fading = np.concatenate([np.zeros_like(salt[:, :1]), salt[:, :-1] - salt[:, 1:]], 1)
    first = np.minimum.reduce([onset(drip[:, :, 0]), onset(poke[:, :, 0]), onset(poke[:, :, 1]), onset(fading)])
    return dict(peak=np.asarray(facts["salt"], np.float32), start=np.asarray(facts["start"], np.float32),
                event=np.stack([first, onset(drip[:, :, 1])], 1).astype(np.int32))


def worms(name, facts, steps):
    """The worms a measure is taken on."""
    task, s = facts["task"].astype(int), info(facts)
    e = s["event"]
    met = (e[:, 0] >= M.STRIDE) & (e[:, 0] + AFTER < steps)
    who = WHO.get(name, "all")
    if who is None:
        raise ValueError(f"the engine does not hand out what {name} reads")
    pick = {
        "all": np.ones(len(task), bool),
        "seeks": np.isin(task, [SALT, BOTH, BEHIND]),
        "met": met & np.isin(task, [DROP, BOTH, FADE, FRONT]),
        "rear": met & (task == REAR),
        "tail": (task == TAIL) & (e[:, 1] > e[:, 0] + 400) & (e[:, 1] < steps - 1100),
    }[who]
    return np.nonzero(pick)[0]


def slopes(name, life):
    """A measure's mean over the worms it is taken on, and its slopes along the kept parts, all worms' rows, zero
    for the others."""
    t, steps = life.trajectory, life.facts["drip"].shape[1]
    rows = worms(name, life.facts, steps)
    if rows.size == 0:
        return None, {p: np.zeros_like(t[p]) for p in t}
    s = jax.tree.map(lambda a: jnp.asarray(a[rows]), info(life.facts))
    of = M.MEASURES[name].of
    value, grad = jax.value_and_grad(lambda tr: jax.vmap(lambda x, y: of(x, y, CELLS))(tr, s).mean())(
        {p: jnp.asarray(t[p][rows]) for p in t})
    wants = {}
    for p in t:
        full = np.zeros_like(t[p])
        full[rows] = np.asarray(grad[p])
        wants[p] = full
    return float(value), wants
