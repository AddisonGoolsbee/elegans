"""`src/brain.rs`: genes to a brain, and one 10 ms step of it."""
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

NEURONS = 302
MUSCLES = 95
SENSES = 19
POOLS = 19
AMINES = 4
JOINTS = 24
DT = 0.01
DRIVE = 6.0
COUPLING = 1.0
NOISE = 0.5
MUSCLE_DRIVE = 3.0
MUSCLE_TONE = 0.3
MUSCLE_TAU = 0.1
AMINE_TAU = 2.0
PEPTIDE_TAU = 10.0
MOOD_EVERY = 10
REACH = 6.0

SENSE_NAMES = [
    "SaltUp", "SaltDown", "OdorUp", "OdorDown", "FoodSmell", "Repellent", "TailRepellent", "Warming", "Oxygen",
    "OxygenDrop", "Nose", "FrontTouch", "BackTouch", "Lawn", "Swallow", "Stretch", "GutClock", "Hunger", "Fed",
]
S = {n: i for i, n in enumerate(SENSE_NAMES)}
AWAKE = ["SaltUp", "SaltDown", "Stretch", "Repellent", "TailRepellent", "FrontTouch", "BackTouch"]
RECEPTORS = [
    ("SaltUp", ["ASEL"]),
    ("SaltDown", ["ASER"]),
    ("OdorUp", ["AWAL", "AWAR"]),
    ("OdorDown", ["AWCL", "AWCR"]),
    ("FoodSmell", ["ASIL", "ASIR", "ASJL", "ASJR", "ASKL", "ASKR", "ASGL", "ASGR", "ADFL", "ADFR"]),
    ("Repellent", ["ASHL", "ASHR", "ADLL", "ADLR", "AWBL", "AWBR"]),
    ("TailRepellent", ["PHAL", "PHAR", "PHBL", "PHBR"]),
    ("Warming", ["AFDL", "AFDR"]),
    ("Oxygen", ["URXL", "URXR", "AQR", "PQR"]),
    ("OxygenDrop", ["BAGL", "BAGR"]),
    ("Nose", ["FLPL", "FLPR", "OLQDL", "OLQDR", "OLQVL", "OLQVR", "IL1L", "IL1R", "IL1DL", "IL1DR", "IL1VL",
              "IL1VR", "ASHL", "ASHR"]),
    ("FrontTouch", ["ALML", "ALMR", "AVM"]),
    ("BackTouch", ["PLML", "PLMR"]),
    ("Lawn", ["CEPDL", "CEPDR", "CEPVL", "CEPVR", "ADEL", "ADER", "PDEL", "PDER"]),
    ("Swallow", ["NSML", "NSMR"]),
    ("Stretch", ["DVA", "PVDL", "PVDR"]),
    ("GutClock", ["AVL", "DVB"]),
    ("Hunger", ["RICL", "RICR"]),
    ("Fed", ["ASIL", "ASIR"]),
]
FEEL = [
    ("DB", "VB", "ahead"),
    ("DA", "VA", "behind"),
    ("AS", "-", "behind"),
    ("SMDD", "SMDV", "head"),
    ("RMDD", "RMDV", "head"),
    ("SMBD", "SMBV", "head"),
    ("RMED", "RMEV", "head"),
]
CHEMICALS = [
    "dopamine", "serotonin", "tyramine", "octopamine", "pdf-1", "pdf-2", "flp-1", "flp-4", "flp-5", "flp-10",
    "flp-13", "flp-15", "flp-17", "flp-18", "flp-21", "nlp-1", "nlp-12", "nlp-24", "ntc-1",
]
ORGANS = ["pharynx", "vulva", "gut"]
PLUS = {"dop-1", "dop-4", "ser-1", "ser-5", "ser-7", "ser-3", "ser-6"}
MINUS = {"dop-2", "dop-3", "lgc-53", "mod-1", "ser-4", "lgc-55", "ser-2", "tyra-2", "tyra-3", "octr-1"}
SECTIONS = ["synapse", "gap", "muscle", "organ", "organ_bias", "bias", "tau", "hold", "fatigue", "rest", "amine",
            "peptide", "sense", "feel", "adapt"]

f32 = np.float32


def number(keys):
    seen = {}
    ids = [seen.setdefault(k, len(seen)) for k in keys]
    return np.array(ids), len(seen)


def rust_round(x):
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def sign_of(receptor):
    if receptor in PLUS:
        return 1.0
    if receptor in MINUS:
        return -1.0
    raise ValueError(f"no sign for {receptor}")


@jax.tree_util.register_static
class Anatomy:
    """The fixed wiring, and which gene feeds which weight. Static to jit, so its index lists stay constants."""

    def __init__(self, path=Path(__file__).resolve().parents[2] / "data" / "brain.json"):
        d = json.loads(Path(path).read_text())
        chemical = sorted(d["chemical"], key=lambda e: (e[1], e[0]))
        self.neurons = d["neurons"]
        names = [n["name"] for n in self.neurons]
        self.index = {n: i for i, n in enumerate(names)}
        cls, n_class = number(n["class"] for n in self.neurons)
        self.classes = n_class
        pair, pairs = number((cls[e[0]], cls[e[1]]) for e in chemical)
        gap = d["gap"]
        gap_pair, gap_pairs = number((min(cls[e[0]], cls[e[1]]), max(cls[e[0]], cls[e[1]])) for e in gap)
        nm = d["neuromuscular"]

        total = np.zeros(NEURONS, f32)
        for e in chemical:
            total[e[1]] += f32(e[2])
        share = np.array([DRIVE * f32(e[2]) / max(total[e[1]], f32(20.0)) for e in chemical], f32)
        gaps = np.zeros(NEURONS, f32)
        for e in gap:
            gaps[e[0]] += f32(e[2])
            gaps[e[1]] += f32(e[2])
        gap_share = np.array([COUPLING * f32(e[2]) / max(np.sqrt(gaps[e[0]] * gaps[e[1]]), f32(10.0)) for e in gap], f32)
        onto = np.zeros(MUSCLES, f32)
        for e in nm:
            onto[e[1]] += f32(e[2])
        muscle_share = np.array([MUSCLE_DRIVE * f32(e[2]) / max(onto[e[1]], f32(1.0)) for e in nm], f32)

        sizes = [pairs, gap_pairs, n_class, n_class * 3, 3, n_class, n_class, n_class, n_class, n_class,
                 len(d["amines"]), len(d["peptides"]), SENSES, len(FEEL), 3]
        self.at = dict(zip(SECTIONS, np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(int)))
        self.len = int(sum(sizes))
        at = self.at

        # Chemical synapses and gap junctions, as rows of one matrix read by [fire, level].
        self.syn_src = np.array([e[0] for e in chemical])
        self.syn_dst = np.array([e[1] for e in chemical])
        self.syn_gene = at["synapse"] + pair
        self.syn_sign = np.array([e[3] for e in chemical], f32)
        self.syn_share = share
        self.expected = np.zeros(NEURONS, f32)
        for k, e in enumerate(chemical):
            self.expected[e[1]] += f32(0.5) * share[k] * f32(e[3])
        self.gap_a = np.array([e[0] for e in gap])
        self.gap_b = np.array([e[1] for e in gap])
        self.gap_gene = at["gap"] + gap_pair
        self.gap_share = gap_share
        self.cls = cls

        self.nm_src = np.array([e[0] for e in nm])
        self.nm_dst = np.array([e[1] for e in nm])
        self.nm_gene = at["muscle"] + cls[self.nm_src]
        self.nm_w = muscle_share * np.array([e[3] for e in nm], f32)
        self.muscle_bias = np.full(MUSCLES, MUSCLE_TONE, f32)
        for k, e in enumerate(nm):
            self.muscle_bias[e[1]] -= f32(0.5) * f32(e[3]) * muscle_share[k]

        organs = d["organs"]
        totals = {o: sum(f32(e[2]) for e in organs if e[1] == o) for o in ORGANS}
        self.org_src = np.array([e[0] for e in organs])
        self.org_dst = np.array([ORGANS.index(e[1]) for e in organs])
        self.org_gene = at["organ"] + cls[self.org_src] * 3 + self.org_dst
        self.org_w = np.array([8.0 * f32(e[2]) / totals[e[1]] for e in organs], f32)

        self.mood_to, self.mood_pool, self.mood_gene, self.mood_sign, self.mood_amine = [], [], [], [], []
        from_at = np.zeros((NEURONS, POOLS), f32)
        done = set()
        for part, kind in [("amines", True), ("peptides", False)]:
            for k, a in enumerate(d[part]):
                m = CHEMICALS.index(a["amine"])
                for i in a["to"]:
                    self.mood_to.append(i)
                    self.mood_pool.append(m)
                    self.mood_gene.append(at["amine" if kind else "peptide"] + k)
                    self.mood_sign.append(sign_of(a["receptor"]) if kind else 1.0)
                    self.mood_amine.append(kind)
                if m not in done:
                    done.add(m)
                    for i in a["from"]:
                        from_at[i, m] += f32(1.0) / f32(len(a["from"]))
        self.amine_from = from_at
        self.mood_to, self.mood_pool, self.mood_gene = map(np.array, (self.mood_to, self.mood_pool, self.mood_gene))
        self.mood_sign = np.array(self.mood_sign, f32)
        self.mood_amine = np.array(self.mood_amine)

        self.sense_s, self.sense_i = [], []
        for s, cells in RECEPTORS:
            if s in AWAKE:
                for c in cells:
                    self.sense_s.append(S[s])
                    self.sense_i.append(self.index[c])
        self.sense_s, self.sense_i = np.array(self.sense_s), np.array(self.sense_i)

        self.feel_i, self.feel_j, self.feel_gene, self.feel_w = [], [], [], []
        for k, (dorsal, ventral, reach) in enumerate(FEEL):
            for i, n in enumerate(self.neurons):
                if n["name"].startswith(dorsal):
                    side = 1.0
                elif n["name"].startswith(ventral):
                    side = -1.0
                else:
                    continue
                if n["row"] is None:
                    continue
                row = f32(n["row"]) - f32(1.0)
                lo, hi = {"ahead": (row - REACH, row - 1.0), "behind": (row + 1.0, row + REACH), "head": (0.0, 4.0)}[reach]
                lo = int(np.clip(rust_round(f32(lo)), 0, JOINTS - 1))
                hi = int(np.clip(rust_round(f32(hi)), lo, JOINTS - 1))
                for j in range(lo, hi + 1):
                    self.feel_i.append(i)
                    self.feel_j.append(j)
                    self.feel_gene.append(at["feel"] + k)
                    self.feel_w.append(side / (8.0 * (hi - lo + 1)))
        self.feel_i, self.feel_j, self.feel_gene = map(np.array, (self.feel_i, self.feel_j, self.feel_gene))
        self.feel_w = np.array(self.feel_w, f32)

        self.pool_rate = np.array([DT * MOOD_EVERY / (AMINE_TAU if m < AMINES else PEPTIDE_TAU) for m in range(POOLS)], f32)

        # Every input to a neuron is one edge reading [fire, level, senses, curvature], sorted by neuron.
        src = np.concatenate([self.syn_src, NEURONS + self.gap_b, NEURONS + self.gap_a, 2 * NEURONS + self.sense_s,
                              2 * NEURONS + SENSES + self.feel_j])
        dst = np.concatenate([self.syn_dst, self.gap_a, self.gap_b, self.sense_i, self.feel_i])
        self.input_order = np.argsort(dst, kind="stable")
        self.input_src, self.input_dst = src[self.input_order], dst[self.input_order]
        self.nm_order = np.argsort(self.nm_dst, kind="stable")
        self.org_order = np.argsort(self.org_dst, kind="stable")
        self.mood_order = np.argsort(self.mood_to, kind="stable")
        self.from_i, self.from_m = np.nonzero(from_at.T)[::-1]
        self.from_w = from_at[self.from_i, self.from_m]


def pin(x, lo, hi):
    """Clamp whose slope passes through, as `gene_slopes` gives genes past a limit the slope at it."""
    return x + jax.lax.stop_gradient(jnp.clip(x, lo, hi) - x)


def grow(v):
    return jnp.exp(pin(v, -4.0, 3.0))


def compile(a: Anatomy, g):
    """`Anatomy::compile`: genes to weights on the fixed edges, each list sorted by where it lands."""
    c = a.cls
    syn = g[a.syn_gene]
    w = a.syn_share * jnp.where(a.syn_sign == 0.0, syn, a.syn_sign * grow(syn))
    gw = a.gap_share * grow(g[a.gap_gene])
    leak = jnp.zeros(NEURONS).at[a.gap_a].add(gw).at[a.gap_b].add(gw)
    sense = 4.0 * grow(g[a.at["sense"] + a.sense_s])
    feel = a.feel_w * g[a.feel_gene]
    inputs = jnp.concatenate([w, gw, gw, sense, feel])[a.input_order]

    hold = g[a.at["hold"] + c]
    rate = DT / (0.1 * jnp.exp(pin(g[a.at["tau"] + c], -1.2, 3.0)))
    mg = g[a.mood_gene]
    amine_w = jnp.where(mg == -jnp.inf, 0.0, 0.5 * grow(jnp.where(mg == -jnp.inf, 0.0, mg)))
    mw = jnp.where(a.mood_amine, a.mood_sign * amine_w, mg)
    return dict(
        inputs=inputs,
        bias=g[a.at["bias"] + c] - a.expected - 0.5 * hold,
        hold=hold,
        fatigue=pin(g[a.at["fatigue"] + c], 0.0, jnp.inf),
        rest=DT / jnp.exp(pin(g[a.at["rest"] + c], -2.0, 3.5)),
        rate=rate,
        jitter=NOISE * jnp.sqrt(rate),
        decay=1.0 / (1.0 + rate * (1.0 + leak)),
        muscle=(a.nm_w * grow(g[a.nm_gene]))[a.nm_order],
        muscle_bias=jnp.asarray(a.muscle_bias),
        organ=(a.org_w * grow(g[a.org_gene]))[a.org_order],
        organ_bias=g[a.at["organ_bias"] : a.at["organ_bias"] + 3],
        pool_rate=jnp.asarray(a.pool_rate),
        mood=mw[a.mood_order],
        adapt=DT / (2.0 * jnp.exp(pin(g[a.at["adapt"] : a.at["adapt"] + 3], -2.0, 2.0))),
        wiring=a,
    )


def col(v, x):
    """`v`, one value per row, shaped to broadcast against `x`, which may carry worms on trailing axes."""
    v = jnp.asarray(v)
    return v.reshape(v.shape + (1,) * (x.ndim - v.ndim))


def spread(x, w, src, dst, rows):
    """Sum of `w * x[src]` into `rows` rows by `dst`, which is sorted. Its slope sums back by `src` the same way,
    keeping only `x` for the reverse pass rather than every edge's input."""
    back = np.argsort(src, kind="stable")
    src_b, dst_b, undo = src[back], dst[back], np.argsort(back)

    def run(x, w):
        return jax.ops.segment_sum(col(w, x[src]) * x[src], dst, rows, indices_are_sorted=True)

    def slope(res, dy):
        x, w = res
        d = dy[dst_b]
        dw = (x[src_b] * d).reshape(len(src), -1).sum(1)[undo]
        dx = jax.ops.segment_sum(col(w[back], d) * d, src_b, x.shape[0], indices_are_sorted=True)
        return dx, dw

    f = jax.custom_vjp(run)
    f.defvjp(lambda x, w: (run(x, w), (x, w)), slope)
    return f(x, w)


def release(x):
    return 0.5 + 0.5 * x / (1.0 + jnp.abs(x))


# xorshift32 is linear over bits, so the state k draws on is a fixed bit matrix times the state now. Each step
# jumps to every 16th draw at once, then runs 16 draws on from all those starts side by side.
def _xorshift(v):
    v = v ^ (v << np.uint32(13))
    v = v ^ (v >> np.uint32(17))
    return v ^ (v << np.uint32(5))


def _jumps():
    cols = np.zeros((NEURONS, 32), np.uint32)
    v = (np.uint32(1) << np.arange(32, dtype=np.uint32)).astype(np.uint32)
    for k in range(NEURONS):
        v = _xorshift(v)
        cols[k] = v
    return cols


BLOCK = 16
BLOCKS = -(-NEURONS // BLOCK)
STARTS = np.concatenate([(np.uint32(1) << np.arange(32, dtype=np.uint32))[None], _jumps()[BLOCK - 1 :: BLOCK]])[:BLOCKS]


def seeds(seed, lanes=16):
    """`Noise::new`: the starting state of each lane."""
    h = np.uint32(seed) ^ np.uint32(0x9E3779B9)
    out = np.zeros(lanes, np.uint32)
    with np.errstate(over="ignore"):
        for l in range(lanes):
            for _ in range(3):
                h = np.uint32((h ^ (h >> np.uint32(15))) * np.uint32(0x2C1B3C6D) + np.uint32(0x9E3779B9))
                h ^= h >> np.uint32(12)
            out[l] = h | np.uint32(1)
    return out


def draws(state):
    """The 302 draws of one step, uniform in [-1, 1), and the state after them. Worms, if any, trail."""
    bits = (state >> col(np.arange(32, dtype=np.uint32), state[None])) & jnp.uint32(1)
    x = jnp.where(bits.astype(bool), col(STARTS, bits[None]), jnp.uint32(0))
    v = jax.lax.reduce(x, np.uint32(0), jax.lax.bitwise_xor, (1,))

    def one(v, _):
        v = _xorshift(v)
        return v, v

    v = jnp.swapaxes(jax.lax.scan(one, v, None, BLOCK)[1], 0, 1).reshape(BLOCKS * BLOCK, *state.shape)[:NEURONS]
    u = jax.lax.bitcast_convert_type(v, jnp.int32).astype(jnp.float32) * (1.0 / 2147483648.0)
    return u, v[-1]


def mind_start(worms=()):
    z = jnp.zeros((NEURONS, *worms))
    return dict(level=z, tired=z + 0.5, muscle=jnp.zeros((MUSCLES, *worms)), organ=jnp.zeros((3, *worms)),
                chemical=jnp.zeros((POOLS, *worms)), mood=z)


def mind_step(b, m, senses, curvature, tick, noise):
    """`Mind::step`. `tick` is the step count, `noise` the xorshift state. Returns both new. Every array holds
    one worm, or worms on trailing axes."""
    a = b["wiring"]
    level = m["level"]
    fire = release(level)

    def refresh(cm):
        chemical, _ = cm
        pool = spread(fire, a.from_w, a.from_i, a.from_m, POOLS)
        chemical = chemical + col(b["pool_rate"], chemical) * (pool - chemical)
        return chemical, spread(chemical, b["mood"], a.mood_pool[a.mood_order], a.mood_to[a.mood_order], NEURONS)

    chemical, mood = jax.lax.cond(tick % MOOD_EVERY == 0, refresh, lambda cm: cm, (m["chemical"], m["mood"]))
    n, noise = draws(noise)
    into = spread(jnp.concatenate([fire, level, senses, curvature]), b["inputs"], a.input_src, a.input_dst, NEURONS)
    c = lambda k: col(b[k], level)
    x = into + mood + c("bias") + c("hold") * fire - c("fatigue") * (m["tired"] - 0.5)
    tired = m["tired"] + c("rest") * (fire - m["tired"])
    level = (level + c("rate") * x) * c("decay") + c("jitter") * n
    pull = col(b["muscle_bias"], level) + spread(fire, b["muscle"], a.nm_src[a.nm_order], a.nm_dst[a.nm_order], MUSCLES)
    muscle = m["muscle"] + DT / MUSCLE_TAU * (jnp.clip(pull, 0.0, 1.0) - m["muscle"])
    work = spread(fire - 0.5, b["organ"], a.org_src[a.org_order], a.org_dst[a.org_order], 3)
    organ = m["organ"] + DT / 0.3 * (release(2.0 * (work + col(b["organ_bias"], work))) - m["organ"])
    return dict(level=level, tired=tired, muscle=muscle, organ=organ, chemical=chemical, mood=mood), noise


def pull(muscle):
    """`Mind::pull`: dorsal minus ventral at each joint, and their mean."""
    i = np.arange(JOINTS)
    dorsal = 0.5 * (muscle[i] + muscle[24 + i])
    ventral = jnp.concatenate([0.5 * (muscle[48 + i[:23]] + muscle[71 + i[:23]]), muscle[94:95]])
    return dorsal - ventral, 0.5 * (dorsal + ventral)
