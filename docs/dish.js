const LINKS = 25, NEAR = 0.3, USUAL = 2.4, WHOLE = 54, CUTS = 12, FINE = 8, PAST = 6, TRACK = 6000, MARKS = 24, STRIP = 32;

// Half width along the body of an adult, mm from the nose and mm across.
const WIDTHS = [[0, 0.0072], [0.012, 0.0112], [0.03, 0.0145], [0.075, 0.021], [0.14, 0.0285], [0.22, 0.034], [0.35, 0.0385], [0.5, 0.04], [0.65, 0.0385], [0.74, 0.0342], [0.80, 0.0265], [0.84, 0.0168], [0.866, 0.0090], [0.895, 0.0052], [0.935, 0.0031], [0.97, 0.0016], [1, 0.0005]];
function halfWidth(s) {
  if (s <= 0) return WIDTHS[0][1];
  if (s >= 1) return WIDTHS.at(-1)[1];
  const i = WIDTHS.findIndex((p) => p[0] > s) - 1, at = (k) => WIDTHS[Math.max(0, Math.min(WIDTHS.length - 1, k))];
  const [a, b] = [at(i), at(i + 1)], span = b[0] - a[0], t = (s - a[0]) / span;
  const lean = (k) => { const [p, q, r] = [at(k - 1), at(k), at(k + 1)], u = (q[1] - p[1]) / (q[0] - p[0] || 1), v = (r[1] - q[1]) / (r[0] - q[0] || 1); return u * v > 0 ? (2 * u * v) / (u + v) : k === 0 ? v : 0; };
  return a[1] * (1 + 2 * t) * (1 - t) ** 2 + b[1] * t * t * (3 - 2 * t) + span * (lean(i) * t * (1 - t) ** 2 + lean(i + 1) * t * t * (t - 1));
}

const COMMON = `#version 300 es
precision highp float;
const vec2 LIGHT = vec2(-0.6, 0.8);
float hash(vec2 p) { vec3 q = fract(p.xyx * vec3(0.1031, 0.1030, 0.0973)); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
float noise(vec2 p) {
  vec2 i = floor(p), f = p - i; f *= f * (3.0 - 2.0 * f);
  return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + 1.0), f.x), f.y);
}
// Rounder than noise, with no grid showing once light falls across it.
float swell(vec2 p) {
  vec2 i = floor(p), f = p - i, u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0); float v[4];
  for (int k = 0; k < 4; k++) { vec2 c = vec2(k & 1, k >> 1); v[k] = dot(vec2(hash(i + c), hash(i + c + 57.3)) * 2.0 - 1.0, f - c); }
  return 0.5 + 0.8 * mix(mix(v[0], v[1], u.x), mix(v[2], v[3], u.x), u.y);
}
float bump(float x, float at, float wide) { float d = (x - at) / wide; return exp(-d * d); }
// Round grains of mixed sizes, as heights from 0 to 1. Some cells stay empty.
float grains(vec2 p, float full) {
  vec2 i = floor(p); float high = 0.0;
  for (int x = -1; x <= 1; x++) for (int y = -1; y <= 1; y++) {
    vec2 c = i + vec2(x, y); if (hash(c + 71.1) >= full) continue;
    float a = hash(c), size = mix(0.22, 0.62, a * a);
    vec2 d = p - c - 0.5 - 0.42 * (vec2(hash(c + 17.3), hash(c + 41.7)) * 2.0 - 1.0);
    high = max(high, size * sqrt(max(0.0, 1.0 - dot(d, d) / (size * size))));
  }
  return high;
}`;
const FULL = `${COMMON}
uniform vec2 cam, field; out vec2 at, screen;
void main() { vec2 p = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 4.0 - 1.0; at = cam + p * 0.5 * field; screen = p * field / max(field.x, field.y); gl_Position = vec4(p, 0, 1); }`;

// Light coming up through the plate, uneven like a real lamp, then the camera's own grain and dust. Drops are tinted by their real spread.
const AGAR = `
uniform vec4 marks[${MARKS}]; uniform float kinds[${MARKS}]; uniform int count; uniform float time, tint;
float lamp(vec2 screen) {
  float l = 1.0 + 0.24 * dot(screen, vec2(-0.62, 0.78)) - 0.07 * dot(screen, screen);
  l *= 1.0 - 0.10 * bump(length(screen - vec2(-0.52, 0.31)), 0.0, 0.010) - 0.13 * bump(length(screen - vec2(0.61, -0.38)), 0.0, 0.007) - 0.08 * bump(length(screen - vec2(0.18, 0.66)), 0.0, 0.012);
  vec2 blur = screen - vec2(-0.08, -0.46);
  l *= 1.0 + 0.055 * (exp(-dot(blur - vec2(0.01, 0.045), blur - vec2(0.01, 0.045)) * 330.0) - 1.3 * exp(-dot(blur + vec2(0.01, 0.045), blur + vec2(0.01, 0.045)) * 330.0));
  vec2 cell = floor(gl_FragCoord.xy * 0.5) + 131.0 * floor(mod(time * 15.0, 61.0));
  return l * (1.0 + 0.030 * (hash(cell) + hash(cell + 9.7) - 1.0));
}
vec3 agar(vec2 at) {
  vec3 c = vec3(0.620, 0.632, 0.600);
  for (int i = 0; i < count; i++) {
    vec2 d = at - marks[i].xy; float r = length(d);
    if (kinds[i] == 0.0) {
      float wavy = r + 0.05 * (noise(at * 6.0) - 0.5) + 0.02 * (noise(at * 21.0) - 0.5), rim = exp(-pow((wavy - 1.17) / 0.03, 2.0));
      c = mix(c, c * vec3(0.90, 0.88, 0.76), smoothstep(1.21, 1.17, wavy));
      c *= 1.0 - 0.30 * rim * dot(d / max(r, 1e-3), LIGHT);
    } else c = mix(c, c * (kinds[i] == 1.0 ? vec3(0.46, 0.76, 1.16) : vec3(1.10, 0.50, 0.72)), tint * marks[i].w * exp(-0.5 * r * r / (marks[i].z * marks[i].z)));
  }
  return c;
}`;
// The agar's surface: how it catches the light, and its grit. It stays put, so it is drawn once and kept.
const SURFACE = `${COMMON}
uniform vec4 marks[${MARKS}]; uniform float kinds[${MARKS}]; uniform int count; uniform vec2 from; uniform float dot_, pixel; out vec4 color;
float lawn(vec2 at) {
  float on = 0.0;
  for (int i = 0; i < count; i++) if (kinds[i] == 0.0) on = max(on, smoothstep(1.21, 1.10, length(at - marks[i].xy)));
  return on;
}
// Bumps in the agar. Each kind fades out once it is too fine for the pixels.
float relief(vec2 p, float dot_, float food) {
  vec2 w = p + 0.10 * vec2(swell(p * 3.1), swell(p * 3.1 + 9.0));
  float h = 0.034 * swell(w * 1.1) + 0.0065 * swell(w * 4.3 + 3.0) + 0.0024 * swell(w * 13.0);
  vec2 along = vec2(0.94 * p.x + 0.34 * p.y, 0.94 * p.y - 0.34 * p.x);
  float rough = smoothstep(0.38, 0.75, swell(p * 2.3 + 40.0)), fine = smoothstep(0.012, 0.004, dot_), finer = smoothstep(0.0050, 0.0016, dot_), calm = mix(0.10, 1.0, smoothstep(0.0004, 0.0020, dot_));
  h += calm * (0.2 + rough) * smoothstep(0.02, 0.006, dot_) * 0.00058 * swell(along * vec2(11.0, 47.0));
  if (fine > 0.0) {
    h += calm * fine * (0.4 + rough + food) * (0.00034 * swell(along * vec2(38.0, 105.0)) + 0.00032 * swell(mat2(0.80, 0.60, -0.60, 0.80) * p * 96.0));
    // Fuzzy flecks of slime and stray bacteria.
    vec2 bent = p + 0.055 * (vec2(swell(p * 19.0), swell(p * 19.0 + 30.0)) - 0.5) + 0.02 * (vec2(swell(p * 60.0), swell(p * 60.0 + 30.0)) - 0.5);
    float fleck = grains(bent * 4.2, 0.20);
    h += calm * fine * 0.0012 * fleck * fleck * swell(p * 48.0);
  }
  if (finer > 0.0) {
    h += calm * finer * (0.5 + rough + 2.0 * food) * 0.00015 * swell(mat2(0.54, 0.84, -0.84, 0.54) * p * 310.0);
    // Beads and dust, sharp and small.
    h += finer * (0.0010 * grains(p * 120.0 + 31.0, 0.0025) + 0.0005 * grains(p * 310.0 + 3.0, 0.009));
    // Short scratches, in patches, broken up so no two look alike.
    float patch_ = smoothstep(0.52, 0.80, swell(p * 3.3 + 70.0));
    if (patch_ > 0.0) {
      vec2 cut = mat2(0.88, -0.47, 0.47, 0.88) * (p + 0.022 * vec2(swell(p * 17.0), swell(p * 17.0 + 5.0)));
      h += finer * 0.00045 * patch_ * smoothstep(0.35, 0.70, swell(p * 60.0 + 12.0)) * (grains(cut * vec2(21.0, 170.0), 0.22) + 0.6 * grains(cut * vec2(47.0, 290.0) + 9.0, 0.30));
    }
  }
  return h;
}
void main() {
  vec2 at = from + gl_FragCoord.xy * pixel; float reach = max(0.0010, 0.75 * dot_), food = lawn(at);
  float slope = (relief(at - LIGHT * reach, dot_, food) - relief(at + LIGHT * reach, dot_, food)) / (2.0 * reach);
  vec2 bent = at + 0.007 * (vec2(noise(at * 130.0), noise(at * 130.0 + 7.0)) - 0.5);
  float grit = max(grains(bent * 110.0 + 31.0, 0.0012), 0.8 * grains(bent * 240.0 + 3.0, 0.004)), speck = smoothstep(0.012, 0.004, dot_) * smoothstep(0.05, 0.60, grit) * (0.4 + 0.6 * noise(at * 5.0));
  float tone = clamp(mix(1.9, 0.6, smoothstep(0.004, 0.025, dot_)) * slope, -0.30, 0.30) + 0.05 * (noise(at * 0.9 + 60.0) - 0.5);
  color = vec4(0.5 + 1.5 * tone, speck, 0, 1);
}`;
const GROUND = `${COMMON}${AGAR}
uniform sampler2D surface; uniform vec2 across;
in vec2 at, screen; out vec4 color;
void main() {
  vec2 seen = texture(surface, at / across).xy;
  vec3 c = agar(at) * lamp(screen) * (1.0 + (seen.x - 0.5) / 1.5) * (1.0 - 0.34 * seen.y);
  float edge = length(at) - 26.0;
  color = vec4(c * mix(1.0, 0.30, smoothstep(0.0, 0.2, edge)) * (1.0 - 0.95 * smoothstep(0.35, 0.45, edge)), 1);
}`;

const TRACK_VERTEX = `${COMMON}
uniform vec2 cam, field;
layout(location = 0) in vec2 place; layout(location = 1) in vec2 more; out vec2 v;
void main() { v = more; gl_Position = vec4((place - cam) / (0.5 * field), 0, 1); }`;
const TRACK_PIXEL = `${COMMON}
in vec2 v; out vec4 color;
void main() { color = vec4(0.12, 0.13, 0.11, 0.30 * v.y * exp(-4.0 * v.x * v.x)); }`;

const WORM_VERTEX = `${COMMON}
uniform vec2 cam, field;
layout(location = 0) in vec2 place; layout(location = 1) in vec3 more; layout(location = 2) in vec2 ahead;
out vec2 q, dir, at, screen; out float r;
void main() { at = place; q = more.xy; r = more.z; dir = ahead; screen = (place - cam) / (0.5 * max(field.x, field.y)); gl_Position = vec4((place - cam) / (0.5 * field), 0, 1); }`;
// Where a spot inside the body is now. Organs are loose: they slide to the inside of a bend and get squeezed along it, each grain a little differently.
const INNER = `${COMMON}
uniform sampler2D spine; uniform vec2 cam, field; uniform float plump, time, throat, dot_, share;
void spot(vec2 p, float loose, vec2 own, out vec2 at, out vec2 head) {
  float n = clamp(p.x * ${(LINKS * FINE).toFixed(1)} + ${PAST.toFixed(1)}, 0.0, ${(LINKS * FINE + 2 * PAST).toFixed(1)} - 0.001); int i = int(n);
  vec4 b = mix(texelFetch(spine, ivec2(i, 1), 0), texelFetch(spine, ivec2(i + 1, 1), 0), fract(n));
  float v = p.y / b.x, free = loose * max(0.0, 1.0 - v * v), slow = sin(p.x * 31.0 - time * 0.9) + sin(p.x * 17.0 + time * 0.57);
  p.y += free * (b.x * (0.30 * b.y + 0.035 * slow) + 0.0022 * own.y * b.y);
  p.x += free * (0.0085 * b.z + 0.0026 * own.x * b.y + 0.0010 * slow);
  n = clamp(p.x * ${(LINKS * FINE).toFixed(1)} + ${PAST.toFixed(1)}, 0.0, ${(LINKS * FINE + 2 * PAST).toFixed(1)} - 0.001); i = int(n);
  vec4 s = mix(texelFetch(spine, ivec2(i, 0), 0), texelFetch(spine, ivec2(i + 1, 0), 0), fract(n));
  head = normalize(s.zw); at = s.xy + plump * p.y * vec2(-head.y, head.x);
}`;
// Round things: droplets, nuclei, cells, eggs. Out of focus ones are softer. red is how the light catches it, green what it absorbs, blue what it gathers like a lens.
const BLOB_VERTEX = `${INNER}
layout(location = 0) in vec4 shape; layout(location = 1) in vec4 look; layout(location = 2) in vec4 more;
out vec2 l; flat out vec2 size, lit; flat out vec4 how; flat out float hollow;
void main() {
  vec2 at, head, own = vec2(hash(vec2(gl_InstanceID, 1)), hash(vec2(gl_InstanceID, 2))) * 2.0 - 1.0; spot(shape.xy, more.x, own, at, head);
  float c = cos(look.x), s = sin(look.x); vec2 u = vec2(c * head.x - s * head.y, s * head.x + c * head.y), w = vec2(-u.y, u.x);
  float squeeze = 1.0 - 0.16 * more.w * throat * max(0.0, sin(time * 31.0));
  size = max(shape.zw * plump * vec2(1.0, squeeze), 0.9 * dot_);
  float faint = min(1.0, shape.z * shape.w * plump * plump / (size.x * size.y)), soft = max(look.y, 0.6 * dot_);
  how = vec4(soft / min(size.x, size.y), look.z * faint / sqrt(share), look.w * faint / share, more.y * faint / share); hollow = more.z;
  lit = vec2(dot(LIGHT, u), dot(LIGHT, w));
  l = (vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.0 - 1.0) * (size + 1.6 * soft);
  gl_Position = vec4((at + l.x * u + l.y * w - cam) / (0.5 * field), 0, 1);
}`;
const BLOB_PIXEL = `${COMMON}
in vec2 l; flat in vec2 size, lit; flat in vec4 how; flat in float hollow; out vec4 color;
void main() {
  vec2 e = l / size; float t = length(e), b = how.x, in_ = smoothstep(1.0 + b, max(0.0, 1.0 - b), t);
  float wall = 0.07 + b, off = (t - 0.95) / wall, fall = mix(-t / sqrt(max(0.0, 1.0 - t * t) + 0.10 + b * b) * in_, -1.5 * off * exp(-off * off), hollow);
  float side = min(size.x, size.y) * dot(l / (size * size), lit) / max(t, 1e-3);
  color = vec4(how.y * fall * side, how.w * in_, how.z * (in_ * (1.0 - t * t) - 0.8 * exp(-off * off)), 0);
}`;
// Long things: membranes (0), the step where one tissue ends (1), and whole tubes (2).
const CORD_VERTEX = `${INNER}
layout(location = 0) in vec4 shape; layout(location = 1) in vec4 look; layout(location = 2) in vec2 more;
out float t; out vec3 how; out float lit; flat out int kind;
void main() {
  vec2 at, head; spot(shape.xy, more.x, vec2(0), at, head);
  vec2 n = shape.z * head + shape.w * vec2(-head.y, head.x); float wide = max(look.x * plump, 1.1 * dot_);
  kind = int(look.w); float reach = kind == 2 ? 1.15 : 2.4; t = (gl_VertexID & 1) == 0 ? -reach : reach;
  how = vec3(look.y * min(1.0, look.x * plump / wide), look.z, 0.0); lit = dot(LIGHT, n);
  gl_Position = vec4((at + t * wide * n - cam) / (0.5 * field), 0, 1);
}`;
const CORD_PIXEL = `${COMMON}
in float t; in vec3 how; in float lit; flat in int kind; out vec4 color;
void main() {
  float in_ = smoothstep(1.12, 0.80, abs(t)), fall = kind == 0 ? -1.6 * t * exp(-t * t) : kind == 1 ? exp(-t * t) : -t / sqrt(max(0.0, 1.0 - t * t) + 0.15) * in_;
  color = vec4(how.x * fall * lit, kind == 2 ? how.y * in_ : 0.0, kind == 0 ? 0.25 * abs(how.x) * exp(-t * t) : 0.0, 0);
}`;

// Every worm is made afresh. x runs from nose to tail and y from belly to back, in mm.
function innards() {
  const blobs = [], dust = [], cords = [], any = (a, b) => a + (b - a) * Math.random(), some = (list) => list[Math.floor(Math.random() * list.length)];
  const bell = () => (any(-1, 1) + any(-1, 1) + any(-1, 1)) / 1.7, step = (a, b, x) => { const t = Math.max(0, Math.min(1, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
  const wander = (...waves) => { const parts = waves.map(([long, size]) => [(2 * Math.PI) / (long * any(0.8, 1.25)), size * any(0.6, 1.2), any(0, 7)]); return (x) => parts.reduce((y, [k, size, from]) => y + size * Math.sin(k * x + from), 0); };
  // deep is how far out of focus it lies, in mm.
  function blob(x, y, a, b, { tilt = 0, deep = 0, power = 0.2, glow = 0, loose = 1, dim = 0, hollow = 0, pump = 0 } = {}) { (a < 0.0013 ? dust : blobs).push([x, y, a, b, tilt, 0.00035 + 0.055 * Math.abs(deep), power, glow, loose, dim, hollow, pump]); }
  function cord(points, wide, power, { kind = 0, loose = 1, dim = 0, fade = 0.12 } = {}) {
    const n = points.length, patchy = kind === 2 ? () => 1 : ((w) => (i) => Math.max(0.12, 0.75 + w(i / n * (points[n - 1][0] - points[0][0]))))(wander([0.045, 0.30], [0.017, 0.28], [0.007, 0.18]));
    points.forEach(([x, y, w = wide], i) => {
      const a = points[Math.max(0, i - 1)], b = points[Math.min(n - 1, i + 1)], dx = b[0] - a[0], dy = b[1] - a[1], long = Math.hypot(dx, dy) || 1, ends = Math.min(1, i / (n * fade), (n - 1 - i) / (n * fade));
      // x runs to the tail and the heading to the nose, so the normal's first part flips.
      const row = [x, y, dy / long, dx / long, w, power * ends * patchy(i), dim * ends, kind, loose, 0];
      if (!i) cords.push(...row);
      cords.push(...row, ...row);
      if (i === n - 1) cords.push(...row);
    });
  }
  const line = (from, to, y, gap = 0.003) => Array.from({ length: Math.ceil((to - from) / gap) + 1 }, (_, i) => { const x = Math.min(to, from + i * gap); return [x, ...[y(x)].flat()]; });

  const turnA = any(0.215, 0.26), turnB = any(0.745, 0.785), wombA = any(0.415, 0.44), wombB = any(0.575, 0.61);
  const gonad = (x) => step(turnA - 0.01, turnA + 0.035, x) * step(turnB + 0.01, turnB - 0.035, x);
  const sway = wander([0.21, 0.13], [0.11, 0.10], [0.06, 0.05]), swell = wander([0.14, 0.06], [0.05, 0.05], [0.023, 0.03]), lean = wander([0.05, 0.16], [0.11, 0.18], [0.027, 0.06]);
  const gutWide = (x) => halfWidth(x) * (0.74 - 0.25 * gonad(x) + swell(x)) * (0.35 + 0.65 * step(0.148, 0.185, x)) * (0.4 + 0.6 * step(0.862, 0.815, x));
  const gutMid = (x) => halfWidth(x) * (0.34 * gonad(x) + sway(x));
  const bore = (x) => gutMid(x) + gutWide(x) * lean(x);

  // Gut: cells packed with droplets on both sides of a narrow channel.
  cord(line(0.148, 0.862, (x) => [gutMid(x), gutWide(x)]), 0, 0.10, { kind: 2, dim: 0.3, fade: 0.03 });
  for (const side of [-1, 1]) {
    cord(line(0.150, 0.862, (x) => gutMid(x) + side * gutWide(x)), 0.0011, 0.34, { fade: 0.03 });
const gape = wander([0.10, 0.0012], [0.035, 0.0011], [0.013, 0.0005]);
    cord(line(0.155, 0.858, (x) => [bore(x) + side * Math.max(0.0005, 0.0019 + gape(x)), 0.0009 + 0.3 * Math.abs(gape(x))], 0.002), 0, 0.21, { fade: 0.03 });
  }
  const cells = []; for (let x = 0.165; x < 0.87; x += any(0.05, 0.085)) for (const side of [-1, 1]) cells.push({ x: x + any(0, 0.03), side, full: any(0.45, 1), big: any(0.8, 1.35) });
  for (const c of cells) { c.y = gutMid(c.x) + c.side * gutWide(c.x) * 0.48; c.r = any(0.0040, 0.0056); blob(c.x, c.y, c.r, c.r * any(0.85, 1), { power: 0.11, deep: 0.006 }); blob(c.x + 0.0006, c.y, 0.0018, 0.0017, { power: 0.22, deep: 0.004 }); }
  for (let i = 0; i < 9000; i++) {
    const x = any(0.150, 0.860), t = any(-1, 1), w = gutWide(x), y = gutMid(x) + t * w * 0.97, deep = any(-1, 1) * Math.sqrt(1 - t * t) * w;
    if (Math.abs(y - bore(x)) < 0.0026) continue;
    const c = cells.reduce((a, b) => (b.side * (y - bore(x)) > 0 && (!a || Math.abs(b.x - x) < Math.abs(a.x - x)) ? b : a), null);
    if (Math.random() > c.full || Math.hypot(x - c.x, y - c.y) < c.r) continue;
    const r = (0.00055 + 0.0011 * Math.random() ** 3) * c.big * (Math.random() < 0.03 ? 1.7 : 1);
    blob(x, y, r, r, { deep, power: any(0.12, 0.32), glow: any(0.07, 0.24), dim: 0.02 });
  }
  // Fat droplets, and loose bits floating in the gap around the organs.
  for (let i = 0; i < 260; i++) { const x = any(0.16, 0.87), r = any(0.0012, 0.0026), y = gutMid(x) + any(-1.1, 1.1) * gutWide(x); blob(x, y, r, r, { deep: any(-0.015, 0.015), power: any(0.12, 0.26), glow: any(0.06, 0.20) }); }
  for (let i = 0; i < 420; i++) { const x = any(0.15, 0.87), a = any(0.003, 0.009); blob(x, bell() * 0.75 * halfWidth(x), a, a * any(0.4, 0.8), { tilt: bell() * 0.6, deep: any(0.006, 0.03), power: any(0.03, 0.09), hollow: some([0, 0, 1]), loose: 0.8 }); }

  // Gonad: small nuclei in a honeycomb that grow into a row of egg cells next to the womb.
  for (const [tip, womb] of [[turnA, wombA], [turnB, wombB]]) {
    const way = Math.sign(womb - tip), grown = womb - way * any(0.075, 0.1), top = wander([0.07, 0.07], [0.03, 0.04]), low = (x) => -0.90 * halfWidth(x), high = (x) => halfWidth(x) * (-0.06 + top(x));
    const [from, to] = [Math.min(tip, womb), Math.max(tip, womb)];
    cord(line(from, to, high), 0.0010, 0.30); cord(line(from, to, low), 0.0010, 0.14);
    for (let x = tip + way * 0.006; way * (grown - x) > 0; x += way * 0.0058) for (let y = low(x) + 0.004; y < high(x) - 0.002; y += 0.0060) {
      const px = x + any(-0.0016, 0.0016), py = y + any(-0.0016, 0.0016), deep = any(-0.016, 0.016), r = any(0.0019, 0.0026);
      blob(px, py, r, r, { power: 0.13, deep, loose: 0.7 }); blob(px, py, r * 1.45, r * 1.4, { power: 0.05, deep, hollow: 1, loose: 0.7 });
      blob(px + any(-0.0004, 0.0004), py, 0.0008, 0.0008, { power: 0.14, deep, loose: 0.7 });
    }
    for (let x = grown, long; way * (womb - x) > 0.006; x += way * long) {
      long = any(0.016, 0.026); const mid = x + (way * long) / 2, y = (low(mid) + high(mid)) / 2, tall = (high(mid) - low(mid)) / 2, tilt = any(-0.12, 0.12);
      blob(mid, y, long * 0.53, tall * 1.02, { tilt, power: 0.07, deep: 0.012, loose: 0.7 }); blob(mid, y, long * 0.51, tall, { tilt, power: 0.16, hollow: 1, deep: 0.006, loose: 0.7 });
      const nx = mid + any(-0.003, 0.003), ny = y + any(-0.2, 0.2) * tall; blob(nx, ny, 0.0052, 0.0050, { power: 0.13, hollow: 0.45, deep: 0.004, loose: 0.7 }); blob(nx + 0.001, ny, 0.0015, 0.0015, { power: 0.20, loose: 0.7 });
      for (let i = 0; i < 90; i++) { const t = any(0, 6.3), d = Math.sqrt(Math.random()) * 0.9; blob(mid + long * 0.5 * d * Math.cos(t), y + tall * d * Math.sin(t), 0.0006, 0.0006, { power: 0.09, deep: any(0, 0.02), loose: 0.7 }); }
    }
  }

  // Eggs, as many as it happens to carry. Younger ones have fewer, larger cells.
  const eggs = [], carried = Math.floor(any(5, 12));
  for (let tries = 0; eggs.length < carried && tries < 600; tries++) {
    const x = any(wombA + 0.012, wombB - 0.012), r = halfWidth(x), a = any(0.0215, 0.026), b = any(0.0125, 0.0155), tilt = bell() * 0.75, y = any(-0.86 * r + b, 0.35 * r);
    if (eggs.every((e) => Math.hypot((e.x - x) / 1.55, e.y - y) > 0.0185)) eggs.push({ x, y, a, b, tilt });
  }
  for (const { x, y, a, b, tilt } of eggs) {
    const deep = any(-0.014, 0.014), look = { tilt, deep, loose: 0.6 }, count = some([1, 2, 4, 8, 16, 28]), c = Math.cos(tilt), s = Math.sin(tilt), size = Math.min(b * 0.92, 0.95 * Math.sqrt((a * b) / count));
    blob(x, y, a, b, { ...look, power: 0.09, dim: 0.05 }); blob(x, y, a, b, { ...look, power: 0.30, hollow: 1 });
    const inside = (u, v) => [x - (c * u - s * v), y + s * u + c * v], put = [];
    for (let tries = 0; put.length < count && tries < 300; tries++) {
      const t = any(0, 6.3), d = count === 1 ? 0 : Math.sqrt(Math.random()), u = (a - size * 0.8) * d * Math.cos(t), v = (b - size * 0.8) * d * Math.sin(t);
      if (put.every((p) => Math.hypot(p[0] - u, p[1] - v) > size * 1.15)) put.push([u, v]);
    }
    for (const [u, v] of put) { const at = inside(u, v), r = size * any(0.85, 1.05); blob(...at, r * (count === 1 ? 1.5 : 1), r, { ...look, power: 0.10 }); if (count > 1) blob(...at, r, r * 0.95, { ...look, power: 0.11, hollow: 1 }); blob(...at, Math.min(r * 0.45, 0.004), Math.min(r * 0.45, 0.004), { ...look, power: 0.13 }); }
    for (let i = 0; i < 160; i++) { const t = any(0, 6.3), d = Math.sqrt(Math.random()) * 0.93; blob(...inside(a * d * Math.cos(t), b * d * Math.sin(t)), 0.0006, 0.0006, { power: any(0.06, 0.15), deep: any(0, 0.012), loose: 0.6, dim: 0.02 }); }
  }

  // Throat: two bulbs on a tube, with a grinder in the second.
  const throat = (x) => (0.0042 + 0.0084 * Math.exp(-(((x - 0.079) / 0.015) ** 2)) + 0.0112 * Math.exp(-(((x - 0.133) / 0.0115) ** 2))) * step(0.002, 0.012, x), bent = wander([0.09, 0.0012], [0.04, 0.0006]);
  cord(line(0.004, 0.147, (x) => [bent(x), throat(x)], 0.0015), 0, 0.13, { kind: 2, loose: 0.25, fade: 0.05 });
  for (const side of [-1, 1]) { cord(line(0.004, 0.148, (x) => bent(x) + side * throat(x), 0.0015), 0.0008, 0.26, { loose: 0.25, fade: 0.05 }); cord(line(0.006, 0.128, (x) => bent(x) + side * 0.0009, 0.002), 0.0006, 0.24, { loose: 0.25 }); }
  blob(0.079, bent(0.079), 0.0125, 0.0112, { power: 0.07, pump: 1, loose: 0.25 }); blob(0.133, bent(0.133), 0.0112, 0.0135, { power: 0.08, pump: 1, loose: 0.25 });
  blob(0.134, bent(0.134), 0.0036, 0.0030, { power: 0.30, pump: 1, loose: 0.25, dim: 0.15 }); blob(0.130, bent(0.13), 0.0016, 0.0042, { power: 0.20, pump: 1, loose: 0.25 });
  for (let i = 0; i < 110; i++) { const x = some([0.079, 0.133]) + bell() * 0.010, w = throat(x), y = any(-0.85, 0.85) * w; cord([[x, y * 0.25], [x + 0.0005, y * 0.6], [x + 0.0008, y]].map(([a, b]) => [a, b + bent(a)]), 0.0005, 0.09, { loose: 0.25, fade: 0.5 }); }

  // Nuclei and loose tissue of the head and tail, and cells scattered under the skin.
  const nucleus = (x, v, deep) => { const r = any(0.0011, 0.0021), y = v * halfWidth(x); blob(x, y, r * any(1, 1.3), r, { tilt: bell(), power: any(0.10, 0.20), deep, loose: 0.5 }); blob(x, y, 0.0006, 0.0006, { power: 0.13, deep, loose: 0.5 }); };
  for (let i = 0; i < 260; i++) nucleus(0.10 + bell() * 0.045, some([-1, 1]) * any(0.35, 0.88), any(-0.016, 0.016));
  for (let i = 0; i < 70; i++) nucleus(0.850 + bell() * 0.015, any(-0.8, 0.8), any(-0.01, 0.01));
  for (let i = 0; i < 120; i++) nucleus(any(0.16, 0.86), some([-0.90, -0.86, 0.9]), any(-0.006, 0.006));
  for (let i = 0; i < 2200; i++) { const x = Math.random() < 0.65 ? any(0.012, 0.17) : any(0.82, 0.895), v = any(-0.9, 0.9), r = any(0.0005, 0.0012); blob(x, v * halfWidth(x), r, r, { power: any(0.05, 0.15), deep: any(-0.02, 0.02), loose: 0.5 }); }
  for (let i = 0; i < 4200; i++) { const x = any(0.15, 0.88), v = any(-0.93, 0.93), r = any(0.0005, 0.0010); blob(x, v * halfWidth(x), r, r, { power: any(0.04, 0.13), glow: any(0, 0.05), deep: any(0, 0.02), loose: 0.4 }); }

  // Muscle fibres and folds, mostly out of focus.
  for (let i = 0; i < 150; i++) { const x = any(0.05, 0.80), long = any(0.02, 0.07), v = any(-0.92, 0.92), dv = any(-0.10, 0.10); cord(line(x, x + long, (at) => halfWidth(at) * (v + (dv * (at - x)) / long), 0.006), any(0.0006, 0.0014), any(0.02, 0.09), { loose: 0.1, fade: 0.4 }); }
  for (let i = 0; i < 16; i++) { const x = any(0.15, 0.80), long = any(0.03, 0.09), v = any(-0.7, 0.7), curl = wander([0.05, 0.16], [0.02, 0.05]); cord(line(x, x + long, (at) => halfWidth(at) * Math.max(-0.9, Math.min(0.9, v + curl(at))), 0.002), any(0.0008, 0.0013), any(0.12, 0.28), { loose: 0.8, fade: 0.35 }); }
  for (let i = dust.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [dust[i], dust[j]] = [dust[j], dust[i]]; }
  return { blobs: new Float32Array(blobs.flat()), dust: new Float32Array(dust.flat()), cords: new Float32Array(cords) };
}
// q.x runs from the nose to the tail and q.y from belly to back, both in mm. The worm lies on its side.
// Lit from one side, as in Nomarski films: what faces the lamp falls into soft shadow, and what faces away shines.
const WORM_PIXEL = `${COMMON}${AGAR}
uniform sampler2D insides; uniform float shrink;
float dome(float d) { return sqrt(max(0.0, 1.0 - d * d)); }
in vec2 q, dir, at, screen; in float r; out vec4 color;
void main() {
  vec2 left = vec2(-dir.y, dir.x), toward = vec2(-dot(LIGHT, dir), dot(LIGHT, left));
  float vulva = q.y < 0.0 ? bump(q.x, 0.498, 0.0100) : 0.0, girth = r + 0.0026 * vulva;
  float far = (q.x < 0.0 ? length(q) : q.x > 1.0 ? length(q - vec2(1, 0)) : abs(q.y)) - girth;
  float dot_ = length(fwidth(q)) * 0.7, soft = max(0.7 * dot_, 0.0011), skin = smoothstep(soft, -soft, far);
  float side = dot(q.x < 0.0 ? normalize(q) : q.x > 1.0 ? normalize(q - vec2(1, 0)) : vec2(0, sign(q.y)), toward);
  float dark = smoothstep(0.0, 0.8, side), bright = smoothstep(0.0, 0.8, -side), thin = min(1.0, girth / 0.022);

  // The body bends light a little beyond its edge too.
  float out_ = max(far, 0.0);
  vec4 around = vec4(vec3(side > 0.0 ? 0.05 : 0.95), 0.42 * dark * exp(-out_ / max(0.0032, dot_)) + 0.20 * bright * exp(-out_ / max(0.0022, dot_)) + 0.10 * dark * exp(-out_ / 0.013));
  around.a *= smoothstep(0.034, 0.020, far) * thin;
  if (skin <= 0.0) { color = around; return; }

  vec3 seen = texture(insides, gl_FragCoord.xy * shrink / vec2(textureSize(insides, 0))).xyz;
  float depth = max(-far, 0.0), v = clamp(1.0 + far / max(girth, 1e-4), 0.0, 1.0), thick = dome(v) * girth / 0.04;
  float shade = dark * (0.66 * exp(-pow(depth / max(0.0060 * thin, dot_), 2.0)) + 0.44 * exp(-depth / (0.0135 * thin)));
  float line = max(0.0017 * mix(0.6, 1.0, thin), 0.6 * dot_), shine = bright * (0.62 * exp(-pow((depth - 0.7 * line) / line, 2.0)) + 0.10 * exp(-depth / 0.009));
  float level = 1.07 + 0.04 * thick + (0.62 * tanh(1.5 * seen.x) + 0.55 * seen.z) * smoothstep(0.0, 0.0050, depth);
  level *= 1.0 - 0.13 * smoothstep(0.82, 1.0, v) * (1.0 - max(dark, bright));
  // A weak lens cannot gather the light that gut grains scatter, so from far away the gut looks dark.
  vec3 dim = min(seen.y, 1.3) * thick * mix(vec3(0.62, 0.66, 0.76), vec3(0.06, 0.065, 0.10), smoothstep(0.0034, 0.0010, dot_));
  float slit = 0.45 * vulva * bump(q.x, 0.4965, 0.0022) * smoothstep(0.017, 0.004, depth);
  vec3 c = agar(at) * lamp(screen) * exp(-dim) * (level * (1.0 - shade) * (1.0 - slit)) + shine * vec3(0.62, 0.63, 0.61);
  float rest = around.a * (1.0 - skin);
  color = vec4((c * skin + around.rgb * rest) / (skin + rest), skin + rest);
}`;

const OVER = `${COMMON}
uniform float soft, lens; uniform vec4 ring, arrow; uniform vec2 cam, field;
in vec2 at, screen; out vec4 color;
void main() {
  float r = length(screen), dark = lens * (0.20 * smoothstep(0.60, 0.96, r) + 0.78 * smoothstep(0.955, 1.0, r));
  color = vec4(0, 0, 0, dark);
  if (ring.w > 0.0) { float d = abs(length(at - ring.xy) - ring.z) / field.x; color = mix(color, vec4(0.08, 0.08, 0.07, 1), ring.w * smoothstep(2.4 * soft, 1.0 * soft, d)); }
  if (arrow.w >= 0.0) {
    vec2 d = arrow.xy, p = vec2(dot(screen, d), dot(screen, vec2(-d.y, d.x))) - vec2(0.925, 0.0);
    float tip = max(-0.022 - p.x, abs(p.y) * 0.85 + p.x * 0.5 - 0.016);
    vec3 tint = arrow.w == 0.0 ? vec3(0.76, 0.67, 0.32) : arrow.w == 1.0 ? vec3(0.24, 0.55, 0.95) : vec3(0.85, 0.27, 0.51);
    color = mix(color, vec4(tint, 1), smoothstep(2.0 * soft, 0.0, tip));
  }
}`;

export function dishView(canvas) {
  const gl = canvas.getContext("webgl2", { antialias: false, alpha: false });
  if (!gl) throw new Error("the dish needs WebGL 2");
  function program(vertex, pixel) {
    const p = gl.createProgram();
    for (const [kind, text] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, pixel]]) {
      const s = gl.createShader(kind);
      gl.shaderSource(s, text); gl.compileShader(s); gl.attachShader(p, s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    }
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    const at = {};
    for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) { const n = gl.getActiveUniform(p, i).name; at[n.replace("[0]", "")] = gl.getUniformLocation(p, n); }
    return { p, at };
  }
  const ground = program(FULL, GROUND), track = program(TRACK_VERTEX, TRACK_PIXEL), skin = program(WORM_VERTEX, WORM_PIXEL), blob = program(BLOB_VERTEX, BLOB_PIXEL), cord = program(CORD_VERTEX, CORD_PIXEL), lay = program(FULL, SURFACE), over = program(FULL, OVER);
  function mesh(sizes, count, order) {
    const vao = gl.createVertexArray(), stride = sizes.reduce((a, b) => a + b), data = new Float32Array(count * stride), buffer = gl.createBuffer();
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer); gl.bufferData(gl.ARRAY_BUFFER, data.byteLength, gl.DYNAMIC_DRAW);
    sizes.reduce((from, n, i) => { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, n, gl.FLOAT, false, stride * 4, from * 4); return from + n; }, 0);
    if (order) { gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, order, gl.STATIC_DRAW); }
    gl.bindVertexArray(null);
    return { vao, data, send(n) { gl.bindVertexArray(vao); gl.bindBuffer(gl.ARRAY_BUFFER, buffer); gl.bufferSubData(gl.ARRAY_BUFFER, 0, data, 0, n * stride); } };
  }
  const ROWS = LINKS * FINE + 1 + 2 * PAST, order = [];
  for (let i = ROWS - 2; i >= 0; i--) for (let j = 0; j < CUTS; j++) { const a = i * (CUTS + 1) + j, b = a + CUTS + 1; order.push(a, b, a + 1, a + 1, b, b + 1); }
  const flesh = mesh([2, 3, 2], ROWS * (CUTS + 1), new Uint16Array(order)), path = mesh([2, 2], 2 * TRACK), blank = gl.createVertexArray();
  const widths = Array.from({ length: ROWS }, (_, i) => halfWidth((i - PAST) / (LINKS * FINE)));

  if (!gl.getExtension("EXT_color_buffer_float")) throw new Error("the dish needs float textures it can draw into");
  function loaded(data, sizes, each) {
    const vao = gl.createVertexArray(), stride = sizes.reduce((a, b) => a + b);
    gl.bindVertexArray(vao); gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    sizes.reduce((from, n, i) => { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, n, gl.FLOAT, false, stride * 4, from * 4); gl.vertexAttribDivisor(i, each); return from + n; }, 0);
    return { vao, count: data.length / stride };
  }
  const organs = innards(), round = loaded(organs.blobs, [4, 4, 4], 1), tiny = loaded(organs.dust, [4, 4, 4], 1), long = loaded(organs.cords, [4, 4, 2], 0);
  const spine = gl.createTexture(), bones = new Float32Array(ROWS * 8), insides = gl.createTexture(), paint = gl.createFramebuffer();
  let plump = 1, painted = [0, 0], shrink = 1;
  gl.bindTexture(gl.TEXTURE_2D, spine); gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA32F, ROWS, 2);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  // Everything inside adds up, as it does when light passes through all of it.
  function look(throat) {
    gl.bindFramebuffer(gl.FRAMEBUFFER, paint);
    if (painted[0] !== canvas.width || painted[1] !== canvas.height) {
      painted = [canvas.width, canvas.height]; gl.bindTexture(gl.TEXTURE_2D, insides);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, ...painted, 0, gl.RGBA, gl.HALF_FLOAT, null);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, insides, 0);
    }
    // Nothing in there is sharper than 0.4 microns, so up close it needs fewer pixels.
    const dot = Math.max(field / canvas.width, 0.0004), few = Math.max(0.12, Math.min(1, 0.0014 / dot));
    shrink = field / canvas.width / dot;
    gl.viewport(0, 0, painted[0] * shrink, painted[1] * shrink);
    gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT); gl.blendFunc(gl.ONE, gl.ONE); gl.bindTexture(gl.TEXTURE_2D, spine);
    for (const [kind, { vao, count }, share] of [[cord, long, 1], [blob, round, 1], [blob, tiny, few]]) {
      const at = use(kind);
      gl.uniform1f(at.plump, plump); gl.uniform1f(at.time, time); gl.uniform1f(at.dot_, dot); gl.bindVertexArray(vao);
      if (kind === blob) { gl.uniform1f(at.throat, throat); gl.uniform1f(at.share, share); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, Math.round(count * share)); } else gl.drawArrays(gl.TRIANGLE_STRIP, 0, count);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  let w = 1, h = 1, field = USUAL, want = USUAL, cam = null, trail = [], ring = null, time = 0;
  new ResizeObserver(() => {
    const before = least();
    w = canvas.clientWidth; h = canvas.clientHeight;
    const by = before / least(); field *= by; want *= by;
    const fine = Math.min(devicePixelRatio || 1, 2, Math.sqrt(4.5e6 / (w * h)));
    canvas.width = Math.round(w * fine); canvas.height = Math.round(h * fine);
  }).observe(canvas);
  // field is how many mm the view is across, and least is how many it shows along its shorter side, which stays the same when its shape changes.
  const across = () => Math.max(1, w / h), least = () => field / across();

  // A smooth line through the middle of the links, carried on a little past both ends.
  function bend(body) {
    const P = (i, k) => (i < 0 ? 2 * body[k] - body[2 + k] : i > LINKS ? 2 * body[2 * LINKS + k] - body[2 * LINKS - 2 + k] : body[2 * i + k]);
    // Far out the worm would be thinner than a pixel.
    const d = flesh.data, last = LINKS * FINE;
    plump = Math.max(1, (1.5 * field) / w / 0.04);
    let o = 0;
    for (let row = 0; row < ROWS; row++) {
      const n = row - PAST, on = Math.max(0, Math.min(last, n)), i = Math.min(LINKS - 1, Math.floor(on / FINE)), t = on / FINE - i, past = (n - on) / last;
      const x = [0, 0], g = [0, 0];
      for (const k of [0, 1]) {
        const [a, b, c, e] = [P(i - 1, k), P(i, k), P(i + 1, k), P(i + 2, k)];
        x[k] = ((1 - t) ** 3 * a + (3 * t ** 3 - 6 * t * t + 4) * b + (-3 * t ** 3 + 3 * t * t + 3 * t + 1) * c + t ** 3 * e) / 6;
        g[k] = (-((1 - t) ** 2) * a + (3 * t * t - 4 * t) * b + (-3 * t * t + 2 * t + 1) * c + t * t * e) / 2;
      }
      const long = Math.hypot(...g), hx = -g[0] / long, hy = -g[1] / long, r = widths[row], reach = r + 0.034;
      bones.set([x[0] - past * hx, x[1] - past * hy, hx, hy], 4 * row);
      for (let j = 0; j <= CUTS; j++) {
        const y = reach * ((2 * j) / CUTS - 1);
        d[o++] = x[0] - past * hx - plump * y * hy; d[o++] = x[1] - past * hy + plump * y * hx;
        d[o++] = on / last + past; d[o++] = y; d[o++] = r; d[o++] = hx; d[o++] = hy;
      }
    }
    flesh.send(ROWS * (CUTS + 1));
    // How sharply it bends to the left, and how fast that changes along it, both near 1 at most in a crawl.
    const near = (row) => 4 * Math.max(0, Math.min(ROWS - 1, row)), turn = (a, b) => Math.asin(Math.max(-1, Math.min(1, bones[b + 2] * bones[a + 3] - bones[b + 3] * bones[a + 2])));
    const bent = Array.from({ length: ROWS }, (_, row) => Math.max(-1.3, Math.min(1.3, turn(near(row - 7), near(row + 7)) / (14 / last) / 8)));
    for (let row = 0; row < ROWS; row++) bones.set([widths[row], bent[row], Math.max(-1.3, Math.min(1.3, (bent[near(row + 7) / 4] - bent[near(row - 7) / 4]) * 1.5)), 0], 4 * (ROWS + row));
    gl.bindTexture(gl.TEXTURE_2D, spine); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, ROWS, 2, gl.RGBA, gl.FLOAT, bones);
  }
  // Where it has been, only for views too wide to see the worm well.
  function route() {
    const n = trail.length, d = path.data, wide = (2.2 * field) / w, seen = Math.min(1, (field - 4) / 6);
    let o = 0;
    trail.forEach((p, i) => {
      const a = trail[Math.max(0, i - 2)], b = trail[Math.min(n - 1, i + 2)], x = b[0] - a[0], y = b[1] - a[1], long = Math.hypot(x, y) || 1;
      for (const v of [-1, 1]) { d[o++] = p[0] - (wide * v * y) / long; d[o++] = p[1] + (wide * v * x) / long; d[o++] = v; d[o++] = seen * Math.min(1, i / 300); }
    });
    path.send(2 * n);
    return 2 * n;
  }
  function use({ p, at }) { gl.useProgram(p); if (at.cam) gl.uniform2f(at.cam, ...cam); if (at.field) gl.uniform2f(at.field, field, (field * canvas.height) / canvas.width); return at; }

  // The surface wraps around its texture, so a moving camera only needs the strips that just came into view.
  // During a zoom the last one is stretched, and drawn again only when it no longer covers the view or gets too coarse, at half detail until the zoom settles.
  const surface = gl.createTexture(), press = gl.createFramebuffer();
  let kept = { field: 0 };
  function agar(marks) {
    const still = Math.abs(want / field - 1) < 0.03, keep = field <= kept.field && field >= kept.field * (still ? 0.94 : 0.6) && (kept.sharp || !still);
    const sharp = keep ? kept.sharp : still, made = keep ? kept.field : still || field < kept.field ? Math.max(want, field) : Math.max(want, 1.25 * field);
    const view = [canvas.width, canvas.height].map((n) => Math.round(n * (sharp ? 1 : 0.5))), [wide, high] = view.map((n) => n + STRIP + 4), dot = made / view[0], food = marks.filter((m) => m.kind === 0).map((m) => [m.x, m.y]).join(), [x, y] = cam.map((c, k) => STRIP * Math.floor((c / dot - view[k] / 2 - 2) / STRIP));
    gl.bindFramebuffer(gl.FRAMEBUFFER, press); gl.bindTexture(gl.TEXTURE_2D, surface);
    const fits = kept.wide === wide && kept.high === high;
    if (!fits) {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, wide, high, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, surface, 0);
    }
    const same = fits && kept.dot === dot && kept.food === food, dx = same ? x - kept.x : wide, dy = same ? y - kept.y : high, strips = [];
    if (Math.abs(dx) >= wide || Math.abs(dy) >= high) strips.push([x, y, wide, high]);
    else {
      if (dx) strips.push([dx > 0 ? x + wide - dx : x, y, Math.abs(dx), high]);
      if (dy) strips.push([x, dy > 0 ? y + high - dy : y, wide, Math.abs(dy)]);
    }
    kept = { wide, high, dot, food, x, y, field: made, sharp };
    if (strips.length) {
      const at = use(lay); light(at, marks); gl.uniform1f(at.dot_, made / canvas.width); gl.uniform1f(at.pixel, dot);
      gl.viewport(0, 0, wide, high); gl.enable(gl.SCISSOR_TEST); gl.bindVertexArray(blank);
      for (const [l, b, long, tall] of strips) for (let i = Math.floor(l / wide); i * wide < l + long; i++) for (let j = Math.floor(b / high); j * high < b + tall; j++) {
        const x0 = Math.max(l, i * wide), y0 = Math.max(b, j * high);
        gl.scissor(x0 - i * wide, y0 - j * high, Math.min(l + long, (i + 1) * wide) - x0, Math.min(b + tall, (j + 1) * high) - y0);
        gl.uniform2f(at.from, i * wide * dot, j * high * dot); gl.drawArrays(gl.TRIANGLES, 0, 3);
      }
      gl.disable(gl.SCISSOR_TEST);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return [wide * dot, high * dot];
  }

  const spots = new Float32Array(MARKS * 4), kinds = new Float32Array(MARKS);
  function light(at, marks) {
    marks.forEach((m, i) => { spots.set([m.x, m.y, m.sigma ?? 0, m.kind ? 0.28 * Math.min(1, m.peak / m.full) : 0], 4 * i); kinds[i] = m.kind; });
    gl.uniform4fv(at.marks, spots); gl.uniform1fv(at.kinds, kinds); gl.uniform1i(at.count, marks.length); if (at.tint) gl.uniform1f(at.tint, 0.25 + 0.75 * Math.min(1, field / 8));
  }

  return {
    zoomed: (by) => (want = across() * Math.min(WHOLE, Math.max(NEAR, by ? (want * by) / across() : USUAL))),
    field: () => field,
    walked: (x, y) => { const p = trail.at(-1); if (p && Math.hypot(x - p[0], y - p[1]) < 0.008) return; trail.push([x, y]); if (trail.length > TRACK) trail.shift(); },
    where: (e) => { const r = canvas.getBoundingClientRect(), z = field / w; return [(e.clientX - r.left - w / 2) * z + cam[0], (h / 2 - e.clientY + r.top) * z + cam[1]]; },
    touched: (x, y) => (ring = { x, y, t: 0 }),
    draw({ body, marks, goal, dt, speed, throat, bare }) {
      time += dt;
      const mid = [body[24], body[25]];
      if (!cam) cam = [...mid];
      // Bare, every corner stays on the agar.
      const corner = Math.hypot(1, h / w) / 2;
      if (bare) { want = Math.min(want, 25.9 / corner); field = Math.min(field, 25.9 / corner); }
      field = Math.abs(want / field - 1) < 0.002 ? want : field * (want / field) ** Math.min(1, dt * 10);
      const off = [mid[0] - cam[0], mid[1] - cam[1]], far = Math.hypot(...off), slack = Math.max(0, least() - 0.9) * 0.17;
      if (far > slack) for (const k of [0, 1]) cam[k] += off[k] * (1 - slack / far) * Math.min(1, dt * 3 * Math.sqrt(speed));
      // Zoomed out, the plate stays in the middle instead of the worm.
      const out = Math.hypot(...cam), room = Math.max(0, bare ? 25.9 - field * corner : WHOLE / 2 - least() / 2);
      if (out > room) for (const k of [0, 1]) cam[k] *= room / out;

      gl.enable(gl.BLEND);
      gl.viewport(0, 0, canvas.width, canvas.height);
      bend(body); look(throat);
      gl.disable(gl.BLEND);
      const spread = agar(marks);
      gl.viewport(0, 0, canvas.width, canvas.height);
      let at = use(ground);
      light(at, marks); gl.uniform1f(at.time, time); gl.uniform2f(at.across, ...spread);
      gl.bindVertexArray(blank); gl.drawArrays(gl.TRIANGLES, 0, 3);

      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      if (field > 4 && trail.length > 2) { use(track); gl.drawArrays(gl.TRIANGLE_STRIP, 0, route()); }
      gl.bindTexture(gl.TEXTURE_2D, insides);
      at = use(skin); light(at, marks); gl.uniform1f(at.time, time); gl.uniform1f(at.shrink, shrink);
      gl.bindVertexArray(flesh.vao); gl.drawElements(gl.TRIANGLES, order.length, gl.UNSIGNED_SHORT, 0);

      if (ring && (ring.t += dt) > 0.7) ring = null;
      const dx = goal ? goal.x - cam[0] : 0, dy = goal ? goal.y - cam[1] : 0, away = Math.hypot(dx, dy);
      at = use(over);
      gl.uniform1f(at.soft, 1 / canvas.width); gl.uniform1f(at.lens, bare ? 0 : 1);
      gl.uniform4f(at.ring, ring?.x ?? 0, ring?.y ?? 0, ((6 + 40 * (ring?.t ?? 0)) * field) / w, ring ? 1 - ring.t / 0.7 : 0);
      gl.uniform4f(at.arrow, dx / (away || 1), dy / (away || 1), 0, !bare && away > field / 2 + (goal?.kind === 0 ? 1 : 0) ? goal.kind : -1);
      gl.bindVertexArray(blank); gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.bindVertexArray(null);
    },
  };
}
