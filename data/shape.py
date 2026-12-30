"""Turn OpenWorm's 3D neuron tracings into docs/data/shape.json, straightened along the worm.

    git clone --depth 1 https://github.com/openworm/CElegansNeuroML data/raw/neuroml
    python3 data/shape.py

Every point becomes (distance from the nose, height toward the back, distance toward the left), in
units of 0.1 micron on a worm scaled to 1 mm.
"""
import bisect, json, math, pathlib, re

here = pathlib.Path(__file__).parent
cells = here / "raw/neuroml/CElegans/generatedNeuroML2"
names = [n["name"] for n in json.loads((here / "brain.json").read_text())["neurons"]]
# The wiring tables give these two both names.
FILES = {"DB1/3": "DB1", "DB3/1": "DB3"}

SEGMENT = re.compile(r'<segment id="(\d+)" name="([^"]*)">(.*?)</segment>', re.S)
POINT = r'<{} x="([^"]+)" y="([^"]+)" z="([^"]+)" diameter="([^"]+)"'


def segments(name):
    text = (cells / f"{FILES.get(name, name)}.cell.nml").read_text()
    end = {}
    for i, label, body in SEGMENT.findall(text):
        parent = re.search(r'<parent segment="(\d+)"', body)
        near = re.search(POINT.format("proximal"), body)
        far = tuple(map(float, re.search(POINT.format("distal"), body).groups()))
        start = tuple(map(float, near.groups())) if near else end[parent[1]]
        end[i] = far
        yield "soma" in label, start, far


# The two CAN cells run along the midline of each side, so their mean is the center of the body.
line = {}
for n in ("CANL", "CANR"):
    for soma, a, b in segments(n):
        for p in (a, b):
            line.setdefault(round(p[1] / 8), []).append(p[2])
center = sorted((k * 8.0, sum(v) / len(v)) for k, v in line.items())
# They stop short of both ends. The nose is the middle of the ring of sensory tips there.
center.insert(0, (-352.0, 58.0))
center.append((462.0, 46.0))


def smooth(y):
    w = [(math.exp(-(((y - q) / 14) ** 2)), z) for q, z in dense]
    return sum(a * z for a, z in w) / sum(a for a, _ in w)


def between(y):
    k = min(max(bisect.bisect([c[0] for c in center], y), 1), len(center) - 1)
    (a, u), (b, v) = center[k - 1], center[k]
    return u + (v - u) * (y - a) / (b - a)


dense = [(y, between(y)) for y in range(-380, 491, 4)]
path = [(y, smooth(y)) for y in range(-352, 463, 2)]
along = [0.0]
for a, b in zip(path, path[1:]):
    along.append(along[-1] + math.dist(a, b))
SCALE = 1e4 / along[-1]


def straighten(p):
    x, y, z = p[:3]
    k = min(range(len(path)), key=lambda i: (path[i][0] - y) ** 2 + (path[i][1] - z) ** 2)
    a, b = path[max(k - 1, 0)], path[min(k + 1, len(path) - 1)]
    t = math.dist(a, b)
    ty, tz = (b[0] - a[0]) / t, (b[1] - a[1]) / t
    dy, dz = y - path[k][0], z - path[k][1]
    return [round(v * SCALE) for v in (along[k] + dy * ty + dz * tz, dz * ty - dy * tz, x)]


out = []
for n in names:
    body, lines, last = None, [], None
    for soma, a, b in segments(n):
        if soma:
            body = straighten(a) + [round(a[3] / 2 * SCALE)]
            continue
        if a != last:
            lines.append([straighten(a)])
        q = straighten(b)
        if q != lines[-1][-1]:
            lines[-1].append(q)
        last = b
    out.append({"soma": body, "lines": [sum(l, []) for l in lines if len(l) > 1]})

(here.parent / "docs/data/shape.json").write_text(json.dumps(out, separators=(",", ":")))
if __name__ == "__main__":
    pts = [l[i : i + 3] for c in out for l in c["lines"] for i in range(0, len(l), 3)]
    print(len(out), "neurons,", len(pts), "points, scale", round(SCALE, 2))
    for k, axis in enumerate(("along", "back", "left")):
        print(axis, min(p[k] for p in pts), max(p[k] for p in pts))
    print("no soma", [n for n, c in zip(names, out) if not c["soma"]])
