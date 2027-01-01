const LINKS = 25, NEAR = 0.5, USUAL = 2.4, WHOLE = 54, CUTS = 12, FINE = 8, PAST = 6, TRACK = 6000, MARKS = 24;

// Half width along the body of an adult, mm from the nose and mm across.
const WIDTHS = [[0, 0.0072], [0.012, 0.0112], [0.03, 0.0145], [0.075, 0.021], [0.14, 0.0285], [0.22, 0.034], [0.35, 0.0385], [0.5, 0.04], [0.65, 0.0385], [0.76, 0.034], [0.83, 0.0265], [0.88, 0.0175], [0.915, 0.0092], [0.945, 0.0046], [0.975, 0.0021], [1, 0.0005]];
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
    vec2 c = i + vec2(x, y); float a = hash(c), size = mix(0.22, 0.62, a * a);
    vec2 d = p - c - 0.5 - 0.42 * (vec2(hash(c + 17.3), hash(c + 41.7)) * 2.0 - 1.0);
    if (hash(c + 71.1) < full) high = max(high, size * sqrt(max(0.0, 1.0 - dot(d, d) / (size * size))));
  }
  return high;
}`;
const FULL = `${COMMON}
uniform vec2 cam; uniform float field; out vec2 at, screen;
void main() { screen = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 4.0 - 1.0; at = cam + screen * 0.5 * field; gl_Position = vec4(screen, 0, 1); }`;

// Light coming up through the plate, uneven like a real lamp, then the camera's own grain and dust. Drops are tinted by their real spread.
const AGAR = `
uniform vec4 marks[${MARKS}]; uniform float kinds[${MARKS}]; uniform int count; uniform float time;
float lamp(vec2 screen) {
  float l = 1.0 + 0.24 * dot(screen, vec2(-0.62, 0.78)) - 0.07 * dot(screen, screen);
  l *= 1.0 - 0.10 * bump(length(screen - vec2(-0.52, 0.31)), 0.0, 0.010) - 0.13 * bump(length(screen - vec2(0.61, -0.38)), 0.0, 0.007) - 0.08 * bump(length(screen - vec2(0.18, 0.66)), 0.0, 0.012);
  vec2 blur = screen - vec2(-0.08, -0.46);
  l *= 1.0 + 0.055 * (exp(-dot(blur - vec2(0.01, 0.045), blur - vec2(0.01, 0.045)) * 330.0) - 1.3 * exp(-dot(blur + vec2(0.01, 0.045), blur + vec2(0.01, 0.045)) * 330.0));
  vec2 cell = floor(gl_FragCoord.xy * 0.5) + 131.0 * floor(mod(time * 15.0, 61.0));
  return l * (1.0 + 0.030 * (hash(cell) + hash(cell + 9.7) - 1.0));
}
vec3 agar(vec2 at) {
  vec3 c = vec3(0.615, 0.632, 0.605);
  for (int i = 0; i < count; i++) {
    vec2 d = at - marks[i].xy; float r = length(d);
    if (kinds[i] == 0.0) {
      float wavy = r + 0.05 * (noise(at * 6.0) - 0.5) + 0.02 * (noise(at * 21.0) - 0.5), rim = exp(-pow((wavy - 1.17) / 0.03, 2.0));
      c = mix(c, c * vec3(0.90, 0.88, 0.76), smoothstep(1.21, 1.17, wavy));
      c *= 1.0 - 0.30 * rim * dot(d / max(r, 1e-3), LIGHT);
    } else c = mix(c, c * (kinds[i] == 1.0 ? vec3(0.46, 0.76, 1.16) : vec3(1.10, 0.50, 0.72)), marks[i].w * exp(-0.5 * r * r / (marks[i].z * marks[i].z)));
  }
  return c;
}`;
// The agar's surface: how it catches the light, and its grit. It stays put, so it is drawn once and kept.
const SURFACE = `${COMMON}
uniform vec4 marks[${MARKS}]; uniform float kinds[${MARKS}]; uniform int count; uniform vec2 from; uniform float dot_; out vec4 color;
float lawn(vec2 at) {
  float on = 0.0;
  for (int i = 0; i < count; i++) if (kinds[i] == 0.0) on = max(on, smoothstep(1.21, 1.10, length(at - marks[i].xy)));
  return on;
}
// An old track left by some other worm.
float worn(vec2 p, float turn, float apart, float seed) {
  float c = cos(turn), s = sin(turn); p = mat2(c, -s, s, c) * p;
  p.y += 1.6 * noise(vec2(p.x * 0.33, seed)) + 0.5 * noise(vec2(p.x * 0.9, seed + 3.0));
  float lane = floor(p.y / apart), y = p.y - (lane + 0.5) * apart, k = 11.0 + 2.0 * hash(vec2(lane, seed));
  float phase = p.x * k + 3.0 * noise(vec2(p.x * 0.8, lane + seed)), x = (y - 0.085 * sin(phase)) / sqrt(1.0 + pow(0.085 * k * cos(phase), 2.0)) / 0.026;
  return smoothstep(0.35, 0.65, noise(vec2(p.x * 0.45, lane * 7.0 + seed))) * (exp(-pow(abs(x) - 1.25, 2.0) * 4.0) - 0.9 * exp(-x * x * 2.0));
}
// Bumps in the agar. Each kind fades out once it is too fine for the pixels.
float relief(vec2 p, float dot_, float food) {
  vec2 w = p + 0.10 * vec2(swell(p * 3.1), swell(p * 3.1 + 9.0));
  float h = 0.034 * swell(w * 1.1) + 0.0065 * swell(w * 4.3 + 3.0) + 0.0024 * swell(w * 13.0);
  vec2 along = vec2(0.94 * p.x + 0.34 * p.y, 0.94 * p.y - 0.34 * p.x);
  float rough = smoothstep(0.38, 0.75, swell(p * 2.3 + 40.0)), fine = smoothstep(0.012, 0.004, dot_), finer = smoothstep(0.0050, 0.0016, dot_);
  h += (0.2 + rough) * smoothstep(0.02, 0.006, dot_) * 0.00058 * swell(along * vec2(11.0, 47.0));
  h += fine * (0.4 + rough + food) * (0.00034 * swell(along * vec2(38.0, 105.0)) + 0.00032 * swell(mat2(0.80, 0.60, -0.60, 0.80) * p * 96.0));
  h += finer * (0.5 + rough + 2.0 * food) * 0.00015 * swell(mat2(0.54, 0.84, -0.84, 0.54) * p * 310.0);
  h += smoothstep(0.03, 0.01, dot_) * 0.0011 * (worn(p, 0.5, 3.1, 11.0) + worn(p, 2.0, 4.3, 27.0));
  // Fuzzy flecks of slime and stray bacteria.
  vec2 bent = p + 0.055 * (vec2(swell(p * 19.0), swell(p * 19.0 + 30.0)) - 0.5) + 0.02 * (vec2(swell(p * 60.0), swell(p * 60.0 + 30.0)) - 0.5);
  float fleck = grains(bent * 4.2, 0.20);
  h += finer * 0.0011 * fleck * fleck * swell(p * 150.0) + fine * 0.0012 * fleck * swell(p * 48.0);
  return h;
}
void main() {
  vec2 at = from + gl_FragCoord.xy * dot_; float reach = max(0.0016, 0.75 * dot_), food = lawn(at);
  float slope = (relief(at - LIGHT * reach, dot_, food) - relief(at + LIGHT * reach, dot_, food)) / (2.0 * reach);
  vec2 bent = at + 0.007 * (vec2(noise(at * 130.0), noise(at * 130.0 + 7.0)) - 0.5);
  float grit = max(grains(bent * 52.0 + 31.0, 0.0035), 0.8 * grains(bent * 95.0 + 3.0, 0.008)), speck = smoothstep(0.012, 0.004, dot_) * smoothstep(0.05, 0.60, grit) * (0.4 + 0.6 * noise(at * 5.0));
  float tone = clamp(mix(1.9, 0.6, smoothstep(0.004, 0.025, dot_)) * slope, -0.30, 0.30) + 0.05 * (noise(at * 0.9 + 60.0) - 0.5);
  color = vec4(0.5 + 1.5 * tone, speck, 0, 1);
}`;
const GROUND = `${COMMON}${AGAR}
uniform sampler2D surface; uniform float across;
in vec2 at, screen; out vec4 color;
void main() {
  vec2 seen = texture(surface, at / across).xy;
  vec3 c = agar(at) * lamp(screen) * (1.0 + (seen.x - 0.5) / 1.5) * (1.0 - 0.42 * seen.y);
  float edge = length(at) - 26.0;
  color = vec4(c * mix(1.0, 0.30, smoothstep(0.0, 0.2, edge)) * (1.0 - 0.95 * smoothstep(0.35, 0.45, edge)), 1);
}`;

const TRACK_VERTEX = `${COMMON}
uniform vec2 cam; uniform float field;
layout(location = 0) in vec2 place; layout(location = 1) in vec3 more; out vec3 v; out vec2 at;
void main() { v = more; at = place; gl_Position = vec4((place - cam) / (0.5 * field), 0, 1); }`;
// Blended as twice the product, so half gray changes nothing.
const TRACK_PIXEL = `${COMMON}
in vec3 v; in vec2 at; out vec4 color;
void main() {
  float x = v.x * (0.90 + 0.35 * noise(at * 17.0)) + 0.16 * (noise(at * 31.0) - 0.5), dent = 2.2 * x * exp(-4.0 * x * x) - 1.3 * x * exp(-14.0 * pow(abs(x) - 0.70, 2.0));
  float tone = -v.z * (dent * v.y + 0.55 * exp(-14.0 * pow(abs(x) - 0.62, 2.0)) * -1.0 + 0.38 * exp(-5.0 * x * x)) * (0.16 + 0.15 * noise(at * 9.0)) * (0.8 + 0.4 * noise(at * 130.0)) * smoothstep(1.0, 0.75, abs(v.x));
  color = vec4(vec3(0.5 + 0.5 * tone), 1);
}`;

const WORM_VERTEX = `${COMMON}
uniform vec2 cam; uniform float field;
layout(location = 0) in vec2 place; layout(location = 1) in vec3 more; layout(location = 2) in vec2 ahead;
out vec2 q, dir, at, screen; out float r;
void main() { at = place; q = more.xy; r = more.z; dir = ahead; screen = (place - cam) / (0.5 * field); gl_Position = vec4(screen, 0, 1); }`;
// The insides never change shape, so they are drawn once, as slopes for the light to catch and how much gut is in the way.
// Averaging over a soft circle, wider in some places than others, blurs them as a real lens does.
const INSIDES = `${COMMON}
uniform float girths[65]; in vec2 screen; out vec4 color;
float dome(float d) { return sqrt(max(0.0, 1.0 - d * d)); }

const vec4 EGGS[8] = vec4[](vec4(0.424, -0.38, 0.0215, 0.0120), vec4(0.440, 0.16, 0.0190, 0.0125), vec4(0.467, -0.20, 0.0205, 0.0145), vec4(0.529, -0.36, 0.0235, 0.0130), vec4(0.541, 0.18, 0.0200, 0.0120), vec4(0.569, -0.12, 0.0185, 0.0150), vec4(0.596, -0.42, 0.0220, 0.0125), vec4(0.617, 0.02, 0.0165, 0.0120));
const float TILT[8] = float[](0.25, -0.5, 0.9, -0.1, 0.55, -0.7, 0.15, 1.1);

float r;
float throatWidth(float x) {
  return (0.0040 + 0.0084 * bump(x, 0.079, 0.0150) + 0.0112 * bump(x, 0.133, 0.0115)) * smoothstep(0.002, 0.012, x) * smoothstep(0.152, 0.143, x);
}
// Heights of everything inside, for the light to catch. gut says how much gut is in the way.
float inside(vec2 p, out float gut) {
  float whole = p.x, h = 0.0;
  p += 0.0100 * (vec2(noise(p * vec2(34.0, 50.0)), noise(p * vec2(27.0, 46.0) + 20.0)) - 0.5) * smoothstep(0.004, 0.02, r);
  p += 0.0034 * (vec2(noise(p * 150.0 + 5.0), noise(p * 150.0 + 70.0)) - 0.5);
  float v = p.y / max(r, 1e-4), deep = smoothstep(1.0, 0.72, abs(v));

  float w = throatWidth(p.x);
  if (w > 0.0) h += 0.32 * w * dome(p.y / w) + 0.0006 * smoothstep(1.15, 0.9, abs(p.y) / w) - 0.0007 * bump(p.y, 0.0, 0.0013) + 0.0014 * bump(length(p - vec2(0.134, 0.0)), 0.0, 0.0036);

  float eggs = 0.0;
  for (int i = 0; i < 8; i++) {
    vec2 d = p - EGGS[i].xy * vec2(1.0, r); float c = cos(TILT[i]), s = sin(TILT[i]), e = length(mat2(c, -s, s, c) * d / EGGS[i].zw), clear = 0.45 + 0.55 * hash(vec2(i, 3));
    float in_ = smoothstep(1.06, 0.90, e);
    h = mix(h, max(h, 0.0008 * clear * in_ + 0.0026 * clear * dome(e)), in_) + 0.0006 * clear * bump(e, 0.97, 0.10);
    eggs = max(eggs, in_);
  }
  h += 0.0030 * eggs * grains(p * 118.0, 0.7) * 0.55;

  // The two arms of the gonad: a clear band with a loose row of nuclei in it, and smaller ones where it folds back.
  float front = smoothstep(0.235, 0.275, p.x) * smoothstep(0.415, 0.395, p.x), rear = smoothstep(0.628, 0.650, p.x) * smoothstep(0.790, 0.745, p.x), arm = max(front, rear);
  float place = p.x / 0.0190 + 0.5 * noise(vec2(p.x * 40.0, 2.0)), cell = floor(place), off = v + 0.42 + 0.20 * (hash(vec2(cell, 1.0)) - 0.5);
  vec2 d = vec2((fract(place) - 0.5) * 0.0190, off * r);
  float strong = 0.35 + 0.65 * hash(vec2(cell, 6.0));
  h += arm * (0.0017 * strong * exp(-dot(d, d) / 1.5e-5) - 0.0005 * bump(abs(fract(place) - 0.5), 0.5, 0.07) * smoothstep(0.5, 0.2, abs(off)));
  h += arm * 0.0016 * smoothstep(-0.02, 0.10, 0.10 - v) * smoothstep(0.0, 0.1, r);
  h += arm * 0.0030 * 0.35 * grains(p * vec2(125.0, 140.0) + 11.0, 0.8) * smoothstep(0.30, 0.45, v) * smoothstep(0.85, 0.70, v);

  // The gut wanders down the body, a tube with a flat channel through it.
  float middle = 0.10 + 0.17 * sin(p.x * 27.0 + 1.0) + 0.10 * sin(p.x * 61.0) + 0.26 * arm + 0.16 * eggs, wide = mix(0.66, 0.40, arm) + 0.10 * sin(p.x * 44.0 + 2.0);
  float t = (v - middle) / wide, along = smoothstep(0.145, 0.168, p.x) * smoothstep(0.915, 0.870, p.x);
  float tube = along * smoothstep(1.05, 0.95, abs(t)) * (1.0 - 0.75 * eggs);
  gut = tube * (0.62 + 0.38 * smoothstep(0.25, 0.7, noise(p * vec2(30.0, 60.0) + 14.0)));
  h += tube * 0.00052 + 0.0005 * along * bump(abs(t), 1.0, 0.07) + tube * r * 0.04 * dome(t);
  float channel = t + 0.26 * sin(p.x * 36.0 + 0.6), full = smoothstep(0.30, 0.62, noise(p * vec2(22.0, 44.0) + 90.0));
  h += tube * (0.00042 * bump(abs(channel), 0.19, 0.045) - 0.00045 * smoothstep(0.20, 0.13, abs(channel)));
  float calm = tube * smoothstep(0.15, 0.24, abs(channel));
  h += calm * (0.0017 * grains(p * 190.0, 0.30 + 0.4 * full) + 0.0014 * grains(p * 330.0 + 3.0, 0.9) + 0.0011 * noise(p * 230.0));

  // Loose tissue in the head and tail, and long muscle fibres under the skin.
  float ends = smoothstep(0.19, 0.12, whole) * smoothstep(0.015, 0.05, whole) + smoothstep(0.86, 0.90, whole) * smoothstep(0.965, 0.93, whole);
  h += ends * deep * (0.0030 * grains(p * vec2(125.0, 165.0) + 50.0, 0.6) + 0.0012 * noise(p * 330.0));
  h += deep * (0.00055 * noise(p * vec2(75.0, 420.0) + 8.0) + 0.00050 * noise(p * vec2(260.0, 300.0) + 33.0));
  // Creases where two layers slide over each other.
  float crease = v - 0.55 * sin(p.x * 19.0 + 2.6) - 0.25 * noise(vec2(p.x * 60.0, 4.0));
  h += 0.0012 * smoothstep(-0.05, 0.05, crease) * deep * smoothstep(0.35, 0.60, noise(vec2(p.x * 21.0, 7.0)));
  return h;
}
void main() {
  vec2 q = screen * vec2(0.51, 0.045) + vec2(0.5, 0.0), slope = vec2(0); float gut = 0.0;
  float blur = mix(0.0007, 0.0016, smoothstep(0.35, 0.75, noise(q * vec2(13.0, 30.0) + 3.0)));
  for (int k = 0; k < 20; k++) {
    float turn = 2.39996 * float(k), g1, g2; vec2 o = blur * sqrt(-2.0 * log(1.0 - (float(k) + 0.5) / 20.0)) * vec2(cos(turn), sin(turn));
    float h[2];
    for (int e = 0; e < 2; e++) {
      vec2 p = q + (e == 0 ? o : -o); float s = clamp(p.x, 0.0, 1.0) * 64.0; int i = min(63, int(s)); float g;
      r = mix(girths[i], girths[i + 1], s - float(i)); h[e] = inside(p, g); gut += g / 40.0;
    }
    slope += (h[0] - h[1]) * o / (40.0 * blur * blur);
  }
  color = vec4(0.5 + 1.2 * slope, gut, 1);
}`;
// q.x runs from the nose to the tail and q.y from belly to back, both in mm. The worm lies on its side.
// Lit from one side, as in Nomarski films: what faces the lamp falls into soft shadow, and what faces away shines.
const WORM_PIXEL = `${COMMON}${AGAR}
uniform float throat; uniform sampler2D insides;
float dome(float d) { return sqrt(max(0.0, 1.0 - d * d)); }
in vec2 q, dir, at, screen; in float r; out vec4 color;
void main() {
  vec2 left = vec2(-dir.y, dir.x), toward = vec2(-dot(LIGHT, dir), dot(LIGHT, left));
  float vulva = q.y < 0.0 ? bump(q.x, 0.498, 0.0075) : 0.0, girth = r + 0.0034 * vulva;
  float far = (q.x < 0.0 ? length(q) : q.x > 1.0 ? length(q - vec2(1, 0)) : abs(q.y)) - girth;
  float dot_ = length(fwidth(q)) * 0.7, soft = max(0.7 * dot_, 0.0011), skin = smoothstep(soft, -soft, far);
  float side = dot(q.x < 0.0 ? normalize(q) : q.x > 1.0 ? normalize(q - vec2(1, 0)) : vec2(0, sign(q.y)), toward);
  float dark = smoothstep(0.0, 0.8, side), bright = smoothstep(0.0, 0.8, -side), thin = min(1.0, girth / 0.022);

  // The body bends light a little beyond its edge too.
  float out_ = max(far, 0.0);
  vec4 around = vec4(vec3(side > 0.0 ? 0.05 : 0.95), 0.42 * dark * exp(-out_ / max(0.0032, dot_)) + 0.20 * bright * exp(-out_ / max(0.0022, dot_)) + 0.10 * dark * exp(-out_ / 0.013));
  around.a *= smoothstep(0.034, 0.020, far) * thin;
  if (skin <= 0.0) { color = around; return; }

  float beat = 1.0 - 0.12 * throat * sin(time * 31.0) * (bump(q.x, 0.079, 0.02) + bump(q.x, 0.133, 0.014));
  vec3 seen = texture(insides, vec2((q.x + 0.01) / 1.02, 0.5 + q.y * beat / 0.09)).xyz;
  float slope = dot((seen.xy - 0.502) / 1.2, -toward), gut = seen.z;
  float depth = max(-far, 0.0), v = clamp(1.0 + far / max(girth, 1e-4), 0.0, 1.0), thick = dome(v) * girth / 0.04;
  float shade = dark * (0.62 * exp(-pow(depth / max(0.0058 * thin, dot_), 2.0)) + 0.40 * exp(-depth / (0.0150 * thin)));
  float line = max(0.0019 * mix(0.6, 1.0, thin), 0.6 * dot_), shine = bright * (0.60 * exp(-pow((depth - 0.7 * line) / line, 2.0)) + 0.07 * exp(-depth / 0.010));
  float level = 1.05 + 0.05 * thick + 0.31 * tanh(4.4 * slope) * smoothstep(0.0, 0.0065, depth);
  level *= 1.0 - 0.13 * smoothstep(0.82, 1.0, v) * (1.0 - max(dark, bright));
  // A weak lens cannot gather the light that gut grains scatter, so from far away the gut looks dark.
  vec3 dim = gut * thick * mix(vec3(0.46, 0.49, 0.56), vec3(0.05, 0.05, 0.07), smoothstep(0.0034, 0.0010, dot_));
  float slit = 0.45 * vulva * bump(q.x, 0.4965, 0.0022) * smoothstep(0.017, 0.004, depth);
  vec3 c = agar(at) * lamp(screen) * exp(-dim) * (level * (1.0 - shade) * (1.0 - slit)) + shine * vec3(0.62, 0.63, 0.61);
  color = mix(around, vec4(c, 1), skin);
}`;

const OVER = `${COMMON}
uniform float field, soft; uniform vec4 ring; uniform vec4 arrow; uniform vec2 cam;
in vec2 at, screen; out vec4 color;
void main() {
  float r = length(screen), dark = 0.20 * smoothstep(0.60, 0.96, r) + 0.78 * smoothstep(0.955, 1.0, r);
  color = vec4(0, 0, 0, dark);
  if (ring.w > 0.0) { float d = abs(length(at - ring.xy) - ring.z) / field; color = mix(color, vec4(0.08, 0.08, 0.07, 1), ring.w * smoothstep(2.4 * soft, 1.0 * soft, d)); }
  if (arrow.w >= 0.0) {
    vec2 d = arrow.xy, p = vec2(dot(screen, d), dot(screen, vec2(-d.y, d.x))) - vec2(0.925, 0.0);
    float tip = max(-0.022 - p.x, abs(p.y) * 0.85 + p.x * 0.5 - 0.016);
    vec3 tint = arrow.w == 0.0 ? vec3(0.76, 0.67, 0.32) : arrow.w == 1.0 ? vec3(0.24, 0.55, 0.95) : vec3(0.85, 0.27, 0.51);
    color = mix(color, vec4(tint, 1), smoothstep(2.0 * soft, 0.0, tip));
  }
}`;

export function dishView(canvas) {
  const gl = canvas.getContext("webgl2", { antialias: true, alpha: false });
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
  const ground = program(FULL, GROUND), track = program(TRACK_VERTEX, TRACK_PIXEL), skin = program(WORM_VERTEX, WORM_PIXEL), bake = program(FULL, INSIDES), lay = program(FULL, SURFACE), over = program(FULL, OVER);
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
  const flesh = mesh([2, 3, 2], ROWS * (CUTS + 1), new Uint16Array(order)), path = mesh([2, 3], 2 * TRACK), blank = gl.createVertexArray();
  const widths = Array.from({ length: ROWS }, (_, i) => halfWidth((i - PAST) / (LINKS * FINE)));

  const LONG = 2560, TALL = 256, insides = gl.createTexture(), paint = gl.createFramebuffer();
  gl.bindTexture(gl.TEXTURE_2D, insides);
  gl.texStorage2D(gl.TEXTURE_2D, 8, gl.RGBA8, LONG, TALL);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.bindFramebuffer(gl.FRAMEBUFFER, paint);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, insides, 0);
  gl.viewport(0, 0, LONG, TALL);
  gl.useProgram(bake.p); gl.uniform1fv(bake.at.girths, Float32Array.from({ length: 65 }, (_, i) => halfWidth(i / 64)));
  gl.bindVertexArray(blank); gl.drawArrays(gl.TRIANGLES, 0, 3);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.deleteFramebuffer(paint); gl.generateMipmap(gl.TEXTURE_2D);

  let w = 1, field = USUAL, want = USUAL, cam = null, trail = [], ring = null, time = 0;
  new ResizeObserver(() => { w = canvas.clientWidth; canvas.width = canvas.height = Math.round(w * Math.min(devicePixelRatio || 1, 2)); }).observe(canvas);

  // A smooth line through the middle of the links, carried on a little past both ends.
  function bend(body) {
    const P = (i, k) => (i < 0 ? 2 * body[k] - body[2 + k] : i > LINKS ? 2 * body[2 * LINKS + k] - body[2 * LINKS - 2 + k] : body[2 * i + k]);
    // Far out the worm would be thinner than a pixel.
    const d = flesh.data, last = LINKS * FINE, plump = Math.max(1, (1.5 * field) / w / 0.04);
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
      for (let j = 0; j <= CUTS; j++) {
        const y = reach * ((2 * j) / CUTS - 1);
        d[o++] = x[0] - past * hx - plump * y * hy; d[o++] = x[1] - past * hy + plump * y * hx;
        d[o++] = on / last + past; d[o++] = y; d[o++] = r; d[o++] = hx; d[o++] = hy;
      }
    }
    flesh.send(ROWS * (CUTS + 1));
  }
  function groove() {
    const n = trail.length, d = path.data, wide = Math.max(0.045, (2.2 * field) / w);
    let o = 0;
    // Where the tail doubles back the groove would fold over itself, so it fades out there.
    const straight = trail.map((p, i) => {
      const a = trail[Math.max(0, i - 3)], b = trail[Math.min(n - 1, i + 3)], u = [p[0] - a[0], p[1] - a[1]], v = [b[0] - p[0], b[1] - p[1]];
      return i < 3 || i > n - 4 ? 1 : Math.max(0, Math.min(1, ((u[0] * v[0] + u[1] * v[1]) / (Math.hypot(...u) * Math.hypot(...v) || 1) - 0.55) * 4));
    });
    trail.forEach((p, i) => {
      const a = trail[Math.max(0, i - 2)], b = trail[Math.min(n - 1, i + 2)], x = b[0] - a[0], y = b[1] - a[1], long = Math.hypot(x, y) || 1, lx = -y / long, ly = x / long;
      const lit = -0.6 * lx + 0.8 * ly, strong = Math.min(1, i / 300, (n - i) / 4) * Math.min(...straight.slice(Math.max(0, i - 7), i + 8));
      for (const v of [-1, 1]) { d[o++] = p[0] + wide * v * lx; d[o++] = p[1] + wide * v * ly; d[o++] = v; d[o++] = lit; d[o++] = strong; }
    });
    path.send(2 * n);
    return 2 * n;
  }
  function use({ p, at }) { gl.useProgram(p); if (at.cam) gl.uniform2f(at.cam, ...cam); if (at.field) gl.uniform1f(at.field, field); return at; }

  // The surface wraps around its texture, so a moving camera only needs the strips that just came into view.
  const surface = gl.createTexture(), press = gl.createFramebuffer();
  let kept = { size: 0 };
  function agar(marks) {
    const size = canvas.width + 4, dot = field / canvas.width, food = marks.filter((m) => m.kind === 0).map((m) => [m.x, m.y]).join(), x = Math.floor(cam[0] / dot - size / 2), y = Math.floor(cam[1] / dot - size / 2);
    gl.bindFramebuffer(gl.FRAMEBUFFER, press); gl.bindTexture(gl.TEXTURE_2D, surface);
    if (kept.size !== size) {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, size, size, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, surface, 0);
    }
    const same = kept.size === size && kept.dot === dot && kept.food === food, dx = same ? x - kept.x : size, dy = same ? y - kept.y : size, strips = [];
    if (Math.abs(dx) >= size || Math.abs(dy) >= size) strips.push([x, y, size, size]);
    else {
      if (dx) strips.push([dx > 0 ? x + size - dx : x, y, Math.abs(dx), size]);
      if (dy) strips.push([x, dy > 0 ? y + size - dy : y, size, Math.abs(dy)]);
    }
    kept = { size, dot, food, x, y };
    if (strips.length) {
      const at = use(lay); light(at, marks); gl.uniform1f(at.dot_, dot);
      gl.viewport(0, 0, size, size); gl.enable(gl.SCISSOR_TEST); gl.bindVertexArray(blank);
      for (const [l, b, wide, tall] of strips) for (let i = Math.floor(l / size); i * size < l + wide; i++) for (let j = Math.floor(b / size); j * size < b + tall; j++) {
        const x0 = Math.max(l, i * size), y0 = Math.max(b, j * size);
        gl.scissor(x0 - i * size, y0 - j * size, Math.min(l + wide, (i + 1) * size) - x0, Math.min(b + tall, (j + 1) * size) - y0);
        gl.uniform2f(at.from, i * size * dot, j * size * dot); gl.drawArrays(gl.TRIANGLES, 0, 3);
      }
      gl.disable(gl.SCISSOR_TEST);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return size * dot;
  }

  const spots = new Float32Array(MARKS * 4), kinds = new Float32Array(MARKS);
  function light(at, marks) {
    marks.forEach((m, i) => { spots.set([m.x, m.y, m.sigma ?? 0, m.kind ? 0.28 * Math.min(1, m.peak / m.full) : 0], 4 * i); kinds[i] = m.kind; });
    gl.uniform4fv(at.marks, spots); gl.uniform1fv(at.kinds, kinds); gl.uniform1i(at.count, marks.length);
  }

  return {
    zoomed: (by) => (want = Math.min(WHOLE, Math.max(NEAR, by ? want * by : USUAL))),
    field: () => field,
    walked: (x, y) => { const p = trail.at(-1); if (p && Math.hypot(x - p[0], y - p[1]) < 0.008) return; trail.push([x, y]); if (trail.length > TRACK) trail.shift(); },
    where: (e) => { const r = canvas.getBoundingClientRect(), z = field / w; return [(e.clientX - r.left - w / 2) * z + cam[0], (w / 2 - e.clientY + r.top) * z + cam[1]]; },
    touched: (x, y) => (ring = { x, y, t: 0 }),
    draw({ body, marks, goal, dt, speed, throat }) {
      time += dt;
      const mid = [body[24], body[25]];
      if (!cam) cam = [...mid];
      field = Math.abs(want / field - 1) < 0.002 ? want : field * (want / field) ** Math.min(1, dt * 10);
      const off = [mid[0] - cam[0], mid[1] - cam[1]], far = Math.hypot(...off), slack = Math.max(0, field - 0.9) * 0.17;
      if (far > slack) for (const k of [0, 1]) cam[k] += off[k] * (1 - slack / far) * Math.min(1, dt * 3 * Math.sqrt(speed));
      // Zoomed out, the plate stays in the middle instead of the worm.
      const out = Math.hypot(...cam), room = Math.max(0, WHOLE / 2 - field / 2);
      if (out > room) for (const k of [0, 1]) cam[k] *= room / out;

      gl.disable(gl.BLEND);
      const across = agar(marks);
      gl.viewport(0, 0, canvas.width, canvas.height);
      let at = use(ground);
      light(at, marks); gl.uniform1f(at.time, time); gl.uniform1f(at.across, across);
      gl.bindVertexArray(blank); gl.drawArrays(gl.TRIANGLES, 0, 3);

      gl.enable(gl.BLEND);
      if (trail.length > 2) { gl.blendFunc(gl.DST_COLOR, gl.SRC_COLOR); use(track); gl.drawArrays(gl.TRIANGLE_STRIP, 0, groove()); }

      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.bindTexture(gl.TEXTURE_2D, insides);
      at = use(skin); light(at, marks); gl.uniform1f(at.throat, throat); gl.uniform1f(at.time, time);
      bend(body); gl.drawElements(gl.TRIANGLES, order.length, gl.UNSIGNED_SHORT, 0);

      if (ring && (ring.t += dt) > 0.7) ring = null;
      const dx = goal ? goal.x - cam[0] : 0, dy = goal ? goal.y - cam[1] : 0, away = Math.hypot(dx, dy);
      at = use(over);
      gl.uniform1f(at.soft, 1 / canvas.width);
      gl.uniform4f(at.ring, ring?.x ?? 0, ring?.y ?? 0, ((6 + 40 * (ring?.t ?? 0)) * field) / w, ring ? 1 - ring.t / 0.7 : 0);
      gl.uniform4f(at.arrow, dx / (away || 1), dy / (away || 1), 0, away > field / 2 + (goal?.kind === 0 ? 1 : 0) ? goal.kind : -1);
      gl.bindVertexArray(blank); gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.bindVertexArray(null);
    },
  };
}
