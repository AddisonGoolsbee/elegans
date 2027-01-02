"""Grade worm files on every kind of situation, trained kinds and unseen kinds apart.

    uv run python grade.py ../models/worm.json untrained --json out/grade.json [--rust exam.txt] [--engine]

`untrained` stands for the brain training starts from. `--engine` lives the lives in Rust instead of JAX. `--rust` takes what `exam` printed for the same worms,
in the same order, and lines each mark up with the measure nearest it."""
import argparse
import json
import os
import re
import time
from pathlib import Path

os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2")

import jax
import jax.numpy as jnp
import numpy as np

import engine_measures as E
import measures as M
import situations as S
from sim import brain, worm

A = brain.Anatomy()
CELLS = M.cells_of(A)
WORMS = 32
SEED = 7_000_000

# Pass marks, only for the printout: a worm passes when its value is on the right side, or for "in" within the
# 90% range of filmed worms.
PASS = {
    "gait ahead": (">", 0.8), "joints ahead": (">", -0.04), "gait back": (">", 0.8), "joints back": (">", -0.04),
    "speed": ("in", M.SPEED[1]), "back speed": ("in", M.BACK_SPEED[1]), "drift": ("<", 1.0), "wander": ("<", 0.5), "salt": ("<", 0.5), "closest": ("<", 0.8),
    "stay": ("<", 4.0), "steer": ("<", 0.3), "dose": ("<", 10.0), "longest in": ("<", 1.0), "away": (">", 2.0),
    "backed": (">", 0.1), "turn": (">", 45.0), "turned": ("<", 20.0), "quicken": (">", 1.1),
    "held back": ("<", -0.1), "held ahead": (">", 0.1), "reversal": ("in", M.REVERSAL[1]),
    "longest reversal": ("<", M.LONGEST[0]), "reversals a minute": ("in", M.REVERSALS[1]), "known": (">", 0.5), "touch rest": ("<", 0.3),
}

# Exam marks and the measure that answers to each: skill, mark, kind, measure, and +1 where the mark's value
# should rise with the measure or -1 where it should fall.
PAIRS = [
    ("crawl", "crawl like filmed worms", "bare", "gait ahead", 1),
    ("crawl", "every joint right", "bare", "joints ahead", 1),
    ("crawl", "crawl straight, deg/s", "bare", "|drift|", 1),
    ("back up", "back up like filmed worms", "tail", "gait back", 1),
    ("back up", "every joint right in reverse", "tail", "joints back", 1),
    ("back up", "keep backing up while it lasts", "tail", "held back", -1),
    ("find salt", "find salt", "salt", "closest", -1),
    ("find salt", "find salt behind repellent", "behind", "closest", -1),
    ("find salt", "the same within 2 minutes", "behind", "closest", -1),
    ("find salt", "the same, a narrow drop", "behind", "closest", -1),
    ("find salt", "find salt 7 mm away in any direction", "salt", "salt", -1),
    ("find salt", "stay at salt on a grippy plate", "grippy", "stay", -1),
    ("find salt", "stay at a narrow drop", "long salt", "stay", -1),
    ("find salt", "how close it stays, mm", "long salt", "stay", 1),
    ("find salt", "time backing up at salt, s", "long salt", "reversal", 1),
    ("find salt", "times a minute it backs up there", "long salt", "reversals a minute", 1),
    ("find salt", "longest, s", "long salt", "longest reversal", 1),
    ("find salt", "longest on the way there, s", "behind", "longest reversal", 1),
    ("flee repellent", "crawl into a patch", "patch", "longest in", 1),
    ("flee repellent", "back up from a weak drop", "drop", "backed", 1),
    ("flee repellent", "back up from a strong drop", "drop", "backed", 1),
    ("flee repellent", "back up when it lands on the whole worm", "soaked", "backed", 1),
    ("flee repellent", "turn after that, deg", "soaked", "turn", 1),
    ("flee repellent", "how far it gets from them, mm", "side drop", "away", 1),
    ("flee repellent", "repellent a minute, drops 3 to 8 s apart", "side drop", "dose", 1),
    ("flee repellent", "longest stretch in it, s", "side drop", "longest in", 1),
    ("flee repellent", "turn after it, deg", "drop", "turn", 1),
    ("flee repellent", "how long a brief drop sets it back, s", "drop", "backed", 1),
    ("flee repellent", "turn over 45 deg after 5 s of it", "drop", "turn", 1),
    ("flee repellent", "go ahead with both ends in it", "tail", "held ahead", 1),
    ("salt fading", "back up when salt fades", "fade", "backed", 1),
    ("salt fading", "the same, fading 1% a second", "slow fade", "backed", 1),
    ("salt fading", "turn when salt fades, deg", "fade", "turn", 1),
    ("front touch", "back up when touched in front", "front", "backed", 1),
    ("front touch", "the same, touched for 0.1 s", "brief touch", "backed", 1),
    ("front touch", "turn after that, deg", "front", "turn", 1),
    ("tail touch", "speed after a touch behind", "rear", "quicken", 1),
    ("tail touch", "curving after it, deg", "rear", "|turned|", 1),
    ("mutants", "crawl as fast with no dopamine", "mutants", "no dopamine", 1),
    ("mutants", "the same, no serotonin", "mutants", "no serotonin", 1),
    ("mutants", "the same, neither", "mutants", "neither", 1),
    ("neurons", "ten kinds fire as recorded", "neurons", "known", 1),
    ("neurons", "the worst of them", "neurons", "worst", 1),
    ("neurons", "touch neurons at rest", "bare", "touch rest", 1),
]


def start_genes():
    """`Anatomy::set_start`: the brain training starts from."""
    g = np.zeros(A.len, np.float32)
    cls = {n["class"]: A.cls[i] for i, n in enumerate(A.neurons)}
    g[A.at["feel"] : A.at["feel"] + 7] = [3.0, 3.0, 1.0, -3.0, -3.0, -1.0, 0.0]
    for c in ["SMD", "RMD", "DB", "VB", "DA", "VA"]:
        g[A.at["hold"] + cls[c]] = 3.0
    for c, v in [("SMD", 1.0), ("RMD", 1.0), ("DB", 1.0), ("VB", 1.0), ("DD", 0.0), ("VD", 0.0), ("DA", -1.0),
                 ("VA", -1.0), ("AS", -1.0), ("SAB", -2.0), ("SMB", -1.0), ("SIA", -2.0), ("SIB", -2.0), ("VC", -2.0),
                 ("RME", -1.0), ("SAA", -2.0), ("URA", -2.0), ("IL1", -2.0)]:
        g[A.at["muscle"] + cls[c]] = v
    for c, v in [("AVB", 1.5), ("AVA", -1.5)]:
        g[A.at["bias"] + cls[c]] = v
    return g


def genes_of(path):
    """A worm file's genes by section, as `Genome::read` takes them. `untrained` is the starting brain."""
    g = start_genes()
    if path == "untrained":
        return g
    d = json.loads(Path(path).read_text())
    sections = list(A.at.items()) + [(None, A.len)]
    for (name, lo), (_, hi) in zip(sections, sections[1:]):
        v = d["genes"][name]
        assert len(v) == hi - lo, name
        g[lo:hi] = v
    return g


_rollouts = {}
ENGINE = False


def rollout(genes, dish, heading, noise, schedule, keep):
    if ENGINE:
        return E.live(genes, dish, heading, noise, schedule, keep).trajectory
    if keep not in _rollouts:
        _rollouts[keep] = jax.jit(lambda g, d, h, n, s: worm.rollout(g, A, d, h, n, s, keep))
    return _rollouts[keep](genes, dish, heading, noise, schedule)


def measure(name, t, info):
    """Every measure of a kind for each worm, and the sums its neurons are pooled from."""
    names = S.KINDS[name].measures

    def one(t, s):
        out = {m: M.MEASURES[m].of(t, s, CELLS) for m in names}
        if name in S.NEURONS:
            out["known sums"], out["known weights"] = M.known_sums(t, CELLS, 1000)
        return out
    return jax.jit(jax.vmap(one))(t, info)


def speeds(genes):
    """Speed on a bare plate of the worm and of each mutant made from it."""
    dish, heading, noise, schedule, info = S.make("bare", WORMS, SEED)
    keep = S.keep("bare")
    out = {}
    for label, g in [("wild", genes)] + [(label, M.without(A, genes, gone)) for label, gone in M.MUTANTS]:
        t = rollout(g, dish, heading, noise, schedule, keep)
        out[label] = np.asarray(jax.vmap(lambda t: M.speed(t, 1000))(t))
    return out


def grade(path):
    genes = jnp.asarray(genes_of(path))
    got = {}
    for i, name in enumerate(S.KINDS):
        clock = time.time()
        dish, heading, noise, schedule, info = S.make(name, WORMS, SEED + 1000 * i)
        if S.KINDS[name].twin:
            twin = rollout(genes, dish, heading, noise, schedule, S.keep(name))
            dish, heading, noise, schedule, info = S.make(name, WORMS, SEED + 1000 * i, twin=twin)
        t = rollout(genes, dish, heading, noise, schedule, S.keep(name))
        got[name] = {m: np.asarray(v) for m, v in measure(name, t, info).items()}
        print(f"  {path} {name}: {time.time() - clock:.0f} s", flush=True)
    sums = sum(got[k].pop("known sums").sum(0) for k in S.NEURONS)
    weights = sum(got[k].pop("known weights").sum(0) for k in S.NEURONS)
    levels = np.asarray(M.known_levels(jnp.asarray(sums), jnp.asarray(weights)))
    each = np.asarray(M.alike(jnp.asarray(levels)))
    got["neurons"] = {"known": np.array([each.mean()]), "worst": np.array([each.min()]),
                      **{f"{k[0]} {way}": levels[w, c : c + 1] for c, k in enumerate(M.KNOWN) for w, way in enumerate(["ahead", "back"])}}
    v = speeds(genes)
    got["mutants"] = {label: np.array([float(M.kept(v[label].mean(), v["wild"].mean()))]) for label, _ in M.MUTANTS}
    got["mutants"]["wild speed"] = v["wild"]
    return got


def summary(values, name):
    """Mean over worms, and the share that pass, or None where there is no mark or a single number."""
    values = np.asarray(values, np.float64)
    if name == "drift":
        return abs(values.mean()), None
    mark = PASS.get(name)
    if mark is None or values.size == 1:
        return values.mean(), None
    side, at = mark
    passed = {">": lambda: values > at, "<": lambda: values < at, "in": lambda: (values > at[0]) & (values < at[1])}[side]()
    return values.mean(), float(np.mean(passed))


def report(grades):
    paths = list(grades)
    first = grades[paths[0]]
    head = "".join(f"{Path(p).stem:>22}" for p in paths)
    for trained, title in [(True, "TRAINED KINDS"), (False, "UNSEEN KINDS"), (None, "POOLED")]:
        print(f"\n{title:34}{head}   filmed, 90% range   pass mark")
        for kind in first:
            k = S.KINDS.get(kind)
            if (k.trained if k else None) != trained:
                continue
            print(f" {kind}")
            for m in first[kind]:
                row = ""
                for p in paths:
                    mean, passed = summary(grades[p][kind][m], m)
                    row += f"{mean:12.3f}" + (f" ({100 * passed:3.0f}%) " if passed is not None else " " * 8) + "  "
                spec = M.MEASURES.get(m)
                real = f"{spec.real:6.2f}" if spec and spec.real is not None else " " * 6
                real += f" {spec.spread[0]:5.2f} to {spec.spread[1]:5.2f}" if spec and spec.spread else " " * 15
                mark = PASS.get(m)
                label = ("|drift|" if m == "drift" else m) + (f" {spec.unit}" if spec and spec.unit else "")
                print(f"   {label:31}{row}{real}   {mark[0] + ' ' + str(mark[1]) if mark else ''}")


def value(grades, path, kind, name):
    g = grades[path][kind]
    if name.startswith("|"):
        return abs(float(np.mean(g[name.strip("|")])))
    return float(np.mean(g[name]))


def read_exam(path):
    """Values per mark from what `exam` printed, one list per worm."""
    out, skill = {}, None
    for line in Path(path).read_text().splitlines():
        if line and not line.startswith(" ") and line.strip() != "GRADE" and "%" in line:
            skill = line.split("  ")[0].strip().lower()
        m = re.match(r"  (\S.*?)\s+((?:\s*-?[\d.]+ \(\s*\d+%\))+)  ", line)
        if m and skill:
            out[(skill, m.group(1))] = [float(x) for x in re.findall(r"(-?[\d.]+) \(", m.group(2))]
    return out


def compare(grades, exam):
    paths = list(grades)
    print(f"\nEXAM AGAINST MEASURES, {Path(paths[0]).stem} minus {Path(paths[1]).stem}")
    print(f"  {'mark':42}{'exam':>16}{'measure':>30}   agree")
    rows = []
    for skill, mark, kind, name, sign in PAIRS:
        e = exam[(skill, mark)]
        a, b = value(grades, paths[0], kind, name), value(grades, paths[1], kind, name)
        de, dm = e[0] - e[1], a - b
        agree = bool(np.sign(de) == sign * np.sign(dm)) if de != 0 else None
        rows.append(dict(skill=skill, mark=mark, kind=kind, measure=name, exam=e, measures=[a, b], agree=agree))
        word = {True: "yes", False: "NO", None: "exam tied"}[agree]
        print(f"  {mark[:41]:42}{e[0]:8.2f}{e[1]:8.2f}   {kind + ' ' + name:>18}{a:6.2f}{b:6.2f}   {word}")
    return rows


def jsonable(x):
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    return np.asarray(x).tolist()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("worms", nargs="+")
    p.add_argument("--json", type=Path, required=True)
    p.add_argument("--rust", type=Path)
    p.add_argument("--engine", action="store_true")
    args = p.parse_args()
    global ENGINE
    ENGINE = args.engine
    clock = time.time()
    grades = {w: grade(w) for w in args.worms}
    print(f"graded in {time.time() - clock:.0f} s")
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps({"grades": jsonable(grades)}))
    report(grades)
    if args.rust:
        args.json.write_text(json.dumps({"grades": jsonable(grades), "exam": compare(grades, read_exam(args.rust))}))


if __name__ == "__main__":
    main()
