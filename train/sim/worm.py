"""`src/worm.rs` and `src/dish.rs` for one patch of each kind, and whole lives. Arrays hold one worm, or worms on
trailing axes; `rollout` alone takes worms first."""
import math

import jax
import jax.numpy as jnp
import numpy as np

from . import body, brain
from .brain import DT, S, col

HOME = 20.0
GUT_PERIOD = 45.0
STARVE = 1800.0
REFILL = 600.0
TIRING = 10.0
EDGE = 0.15
SMELL_REACH = 4.0
AIR = 21.0
LAWN_OXYGEN = 8.0
WORK = (body.STIFF * body.LINK * body.LINK * body.MAX_CURVATURE / DT).astype(np.float32)


def blob_at(blob, p):
    """Sum over blobs, one [4, ...] or several [n, 4, ...], each as x, y, peak, tight."""
    blob = blob if blob.ndim > p.ndim else blob[None]
    d = p - blob[:, :2]
    return (blob[:, 2] * jnp.exp(-(d * d).sum(1) * blob[:, 3])).sum(0)


def past_edge(lawn, p):
    d = p - lawn[:2]
    return jnp.sqrt((d * d).sum(0)) - lawn[2]


def food_at(lawn, p):
    return jnp.maximum(0.0, jnp.clip(0.5 - past_edge(lawn, p) / EDGE, 0.0, 1.0) * lawn[3])


def odor_at(lawn, p):
    past = jnp.maximum(past_edge(lawn, p), 0.0)
    return lawn[3] * jnp.sqrt(lawn[2] / (lawn[2] + past)) * jnp.exp(-past / SMELL_REACH)


def warmth_at(warmth, p):
    return warmth[0] + warmth[1] * p[0] + warmth[2] * p[1]


def hatch(dish, heading, noise):
    """`Worm::new` at the middle of the dish."""
    b = body.start(heading)
    p = b["head"]
    salt = dish["salt_base0"] + blob_at(dish["salt"], p)
    used_to = jnp.stack([salt, odor_at(dish["lawn"], p), warmth_at(dish["warmth"], p)])
    worms = jnp.shape(heading)
    return dict(body=b, mind=brain.mind_start(worms), used_to=used_to,
                oxygen_was=AIR - LAWN_OXYGEN * food_at(dish["lawn"], p), hunger=jnp.zeros(worms),
                time=jnp.zeros(worms), noise=noise)


def sense(w, b, dish, salt_base, drip, poke, repellent):
    """`Worm::sense`. Returns the senses and the worm with its adaptation moved on."""
    bd = w["body"]
    head = bd["head"]
    tail = head - body.LINK * jnp.stack([bd["cos"].sum(0), bd["sin"].sum(0)])
    lawn = dish["lawn"]
    now = jnp.stack([salt_base + blob_at(dish["salt"], head), odor_at(lawn, head), warmth_at(dish["warmth"], head)])
    food = food_at(lawn, head)
    oxygen = AIR - LAWN_OXYGEN * food
    used = w["used_to"]
    rise = (now - used) / (used + col(np.array([1.0, 0.01, 1.0], np.float32), used))
    hunger = jax.lax.stop_gradient(w["hunger"])
    contact = jax.lax.stop_gradient(bd["contact"]) * 200.0
    gut = jnp.where(jnp.fmod(w["time"], GUT_PERIOD) > GUT_PERIOD - 2.0, 1.0, 0.0)
    gate = jnp.clip(now[2] - HOME + 0.5, 0.0, 1.0)
    raw = {
        "SaltUp": jnp.maximum(10.0 * rise[0], 0.0),
        "SaltDown": jnp.maximum(-10.0 * rise[0], 0.0),
        "OdorUp": jnp.maximum(10.0 * rise[1], 0.0),
        "OdorDown": jnp.maximum(-10.0 * rise[1], 0.0),
        "FoodSmell": now[1],
        "Repellent": blob_at(repellent, head) + drip[0],
        "TailRepellent": blob_at(repellent, tail) + drip[1],
        "Warming": gate * 8.0 * (now[2] - used[2]),
        "Oxygen": (oxygen - 13.0) / 8.0,
        "OxygenDrop": jnp.maximum(w["oxygen_was"] - oxygen, 0.0) / 4.0,
        "Nose": contact[0:2].max(0),
        "FrontTouch": poke[0] + contact[2 : body.LINKS // 2].max(0),
        "BackTouch": poke[1] + contact[body.LINKS // 2 :].max(0),
        "Lawn": food_at(lawn, bd["center"]),
        "Swallow": food * w["mind"]["organ"][0] * (0.4 + 0.6 * hunger),
        "Hunger": hunger,
        "Fed": 1.0 - hunger,
        "Stretch": bd["curvature"].sum(0) / 100.0,
        "GutClock": gut,
    }
    senses = jnp.clip(jnp.stack([raw[n] for n in brain.SENSE_NAMES]), -1.0, 1.0)
    w = dict(w, used_to=used + col(b["adapt"], used) * (now - used), oxygen_was=w["oxygen_was"] + DT / 2.0 * (oxygen - w["oxygen_was"]))
    return senses, food, w


def step(w, b, dish, tick, salt_base, drip, poke, repellent):
    """`Worm::step`. Hunger and self contact are taken as given. `repellent` is the drops on the plate this step,
    [DROPS, 4], given as data: Rust places rain by where the worm was, and its slopes take that as given too."""
    senses, food, w = sense(w, b, dish, salt_base, drip, poke, repellent)
    mind, noise = brain.mind_step(b, w["mind"], senses, w["body"]["curvature"], tick, w["noise"])
    before = w["body"]["curvature"]
    pull, tension = brain.pull(mind["muscle"])
    bd = body.step(w["body"], pull, tension, dish["drag"], dish["wall"], DT)
    work = jnp.maximum(col(WORK, pull) * pull * (bd["curvature"] - before), 0.0).sum(0)
    bite = food * mind["organ"][0]
    hunger = jnp.clip(w["hunger"] + DT * ((1.0 - bite) * (1.0 + work / TIRING) / STARVE - bite / REFILL), 0.0, 1.0)
    return dict(w, body=bd, mind=mind, noise=noise, hunger=jax.lax.stop_gradient(hunger), time=w["time"] + DT), senses


KEEP = ("center", "angle", "curvature", "speed")


def live(b, dish, heading, noise, schedule, keep=KEEP, chunk=None):
    """A life. `schedule` holds the background salt, drips, pokes and repellent drops at each step.
    Returns what `keep` names at each step: body parts, or `level`, `muscle`, `senses`, `head`, `hunger`.
    With `chunk`, the reverse pass keeps only every chunk-th state and runs the rest again, then each step again
    as it goes back through it, so no step's insides are ever stored past that step."""
    steps = schedule["salt_base"].shape[0]

    def one(w, x):
        k, salt_base, drip, poke, repellent = x
        w, senses = step(w, b, dish, k, salt_base, drip, poke, repellent)
        seen = {**w["body"], **w["mind"], "senses": senses, "hunger": w["hunger"]}
        return w, {n: seen[n] for n in keep}

    xs = (jnp.arange(steps), schedule["salt_base"], schedule["drip"], schedule["poke"], schedule["repellent"])
    w = hatch(dish, heading, noise)
    if chunk is None:
        return jax.lax.scan(one, w, xs)[1]
    assert steps % chunk == 0, "steps must be a whole number of chunks"

    @jax.checkpoint
    def part(w, xs):
        return jax.lax.scan(jax.checkpoint(one), w, xs)

    xs = jax.tree.map(lambda a: a.reshape((steps // chunk, chunk) + a.shape[1:]), xs)
    out = jax.lax.scan(part, w, xs)[1]
    return jax.tree.map(lambda a: a.reshape((steps,) + a.shape[2:]), out)


def setup_of(d):
    """A dumped `Setup` as per-worm arrays, worms first."""
    f = lambda a: jnp.asarray(np.moveaxis(a, -1, 0))
    dish = dict(drag=f(d["drag"]), wall=jnp.full(16, d["wall"][0]), salt=f(d["salt"]), lawn=f(d["lawn"]),
                warmth=f(d["warmth"]), salt_base0=f(d["salt_base0"]))
    bad = f(d["repellent"])
    schedule = dict(salt_base=f(d["salt_base"])[:, :, 0], drip=f(d["drip"]), poke=f(d["poke"]),
                    repellent=bad.reshape(bad.shape[:2] + (-1, 4)))
    noise = jnp.asarray(brain.seeds(int(d["seed"][0])))
    return dish, f(d["heading"]), noise, schedule


def rollout(genes, a, dish, heading, noise, schedule, keep=KEEP, chunk=None):
    """`rollout(params, setup) -> trajectory` for a batch of worms sharing one genome, worms first in and out.
    The worms are split evenly over as many CPU devices as divide their number, each running its share alone."""
    b = brain.compile(a, genes)
    last = lambda t: jax.tree.map(lambda x: jnp.moveaxis(x, 0, -1), t)
    first = lambda t: jax.tree.map(lambda x: jnp.moveaxis(x, -1, 0), t)
    share = lambda b, *setup: first(live(b, *last(setup), keep, chunk))
    devices = jax.devices("cpu")
    mesh = jax.sharding.Mesh(devices[: math.gcd(len(devices), heading.shape[0])], ("worms",))
    worms = jax.sharding.PartitionSpec("worms")
    return jax.shard_map(share, mesh=mesh, in_specs=(jax.sharding.PartitionSpec(), worms, worms, worms, worms),
                         out_specs=worms, check_vma=False)(b, dish, heading, noise, schedule)
