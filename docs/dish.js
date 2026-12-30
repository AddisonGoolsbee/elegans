const LINKS = 25, NEAR = 1.1, USUAL = 3.3, WHOLE = 54, CUTS = 12, FINE = 8, PAST = 6, TRACK = 6000, MARKS = 24;

// Half width along the body of an adult, mm from the nose and mm across.
const WIDTHS = [[0, 0.0072], [0.012, 0.0112], [0.03, 0.0145], [0.075, 0.021], [0.14, 0.0285], [0.22, 0.034], [0.35, 0.0385], [0.5, 0.04], [0.65, 0.0385], [0.76, 0.034], [0.84, 0.0265], [0.9, 0.0175], [0.94, 0.0095], [0.97, 0.0045], [1, 0.0008]];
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
}`;
const FULL = `${COMMON}
uniform vec2 cam; uniform float field; out vec2 at, screen;
void main() { screen = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 4.0 - 1.0; at = cam + screen * 0.5 * field; gl_Position = vec4(screen, 0, 1); }`;

// Light coming up through the plate. Drops are tinted by their real spread.
const AGAR = `
uniform vec4 marks[${MARKS}]; uniform float kinds[${MARKS}]; uniform int count;
vec3 agar(vec2 at) {
  vec3 c = vec3(0.755, 0.76, 0.725);
  for (int i = 0; i < count; i++) {
    vec2 d = at - marks[i].xy; float r = length(d);
    if (kinds[i] == 0.0) {
      float wavy = r + 0.05 * (noise(at * 6.0) - 0.5), rim = exp(-pow((wavy - 1.17) / 0.035, 2.0));
      c = mix(c, c * vec3(0.90, 0.86, 0.70) * (1.0 + 0.10 * (noise(at * 38.0) - 0.5)), smoothstep(1.21, 1.17, wavy));
      c *= 1.0 + 0.28 * rim * dot(d / max(r, 1e-3), LIGHT);
    } else c = mix(c, c * (kinds[i] == 1.0 ? vec3(0.40, 0.66, 1.04) : vec3(1.0, 0.38, 0.64)), marks[i].w * exp(-0.5 * r * r / (marks[i].z * marks[i].z)));
  }
  return c;
}`;
const GROUND = `${COMMON}${AGAR}
in vec2 at, screen; out vec4 color;
void main() {
  float dot_ = fwidth(at.x), blotch = noise(at * 1.7) + noise(at.yx * 3.9 + 5.0) - 1.0;
  float grain = (noise(at * 55.0) - 0.5) * smoothstep(0.012, 0.004, dot_) + (noise(at * 23.0) - 0.5) * smoothstep(0.030, 0.010, dot_);
  vec3 c = agar(at) * (1.0 + 0.012 * grain + 0.018 * blotch * smoothstep(0.045, 0.015, dot_) + 0.05 * dot(screen, LIGHT));
  float edge = length(at) - 26.0;
  color = vec4(c * mix(1.0, 0.30, smoothstep(0.0, 0.2, edge)) * (1.0 - 0.95 * smoothstep(0.35, 0.45, edge)), 1);
}`;

const TRACK_VERTEX = `${COMMON}
uniform vec2 cam; uniform float field;
layout(location = 0) in vec2 place; layout(location = 1) in vec3 more; out vec3 v;
void main() { v = more; gl_Position = vec4((place - cam) / (0.5 * field), 0, 1); }`;
// Blended as twice the product, so half gray changes nothing.
const TRACK_PIXEL = `${COMMON}
in vec3 v; out vec4 color;
void main() {
  float x = v.x, dent = 2.0 * x * exp(-3.0 * x * x) - 1.1 * x * exp(-9.0 * pow(abs(x) - 0.72, 2.0));
  float tone = v.z * (0.30 * dent * v.y - 0.035 * exp(-3.0 * x * x)) * smoothstep(1.0, 0.8, abs(x));
  color = vec4(vec3(0.5 + 0.5 * tone), 1);
}`;

const WORM_VERTEX = `${COMMON}
uniform vec2 cam; uniform float field;
layout(location = 0) in vec2 place; layout(location = 1) in vec3 more; layout(location = 2) in vec2 ahead;
out vec2 q, dir, at; out float r;
void main() { at = place; q = more.xy; r = more.z; dir = ahead; gl_Position = vec4((place - cam) / (0.5 * field), 0, 1); }`;
// q.x runs from the nose to the tail and q.y from belly to back, both in mm. The worm lies on its side.
const WORM_PIXEL = `${COMMON}${AGAR}
uniform float throat, time;
in vec2 q, dir, at; in float r; out vec4 color;
float bump(float x, float at, float wide) { float d = (x - at) / wide; return exp(-d * d); }
float dome(float d) { float h = max(0.0, 1.0 - d * d); return h / sqrt(h + 0.06); }

const vec2 EGGS[7] = vec2[](vec2(0.418, -0.30), vec2(0.449, 0.18), vec2(0.478, -0.34), vec2(0.522, -0.28), vec2(0.548, 0.22), vec2(0.580, -0.30), vec2(0.610, 0.12));
const float TILT[7] = float[](0.2, -0.35, 0.1, -0.15, 0.4, -0.2, 0.3);

struct Inside { float height; float gut; float egg; float rim; float gland; };
float throatWidth(float x) {
  float beat = 1.0 + 0.14 * throat * sin(time * 31.0);
  return (0.0042 + 0.0088 * bump(x, 0.079, 0.0135) * beat + 0.0125 * bump(x, 0.133, 0.0105)) * smoothstep(0.002, 0.012, x) * smoothstep(0.150, 0.143, x);
}
// How much slower light gets through here, and what is in the way.
Inside inside(vec2 p, float sharp) {
  Inside o;
  float v = (p.x < 0.0 ? length(p) : p.y) / max(r, 1e-4), body = dome(v);
  o.height = body * r * 0.42;

  float w = throatWidth(p.x), t = w > 0.0 ? dome(p.y / w) : 0.0;
  o.gland = t;
  o.height += t * w * 0.5 - 0.0022 * exp(-pow(p.y / 0.0013, 2.0)) * step(0.004, w);
  o.height += 0.004 * bump(length((p - vec2(0.134, 0.0)) * vec2(1.0, 1.25)), 0.0, 0.0042);

  o.egg = 0.0; o.rim = 0.0;
  for (int i = 0; i < 7; i++) {
    vec2 d = p - EGGS[i] * vec2(1.0, r); float c = cos(TILT[i]), s = sin(TILT[i]);
    float e = length(mat2(c, -s, s, c) * d / vec2(0.0235, 0.0142));
    o.egg = max(o.egg, smoothstep(1.03, 0.94, e)); o.rim = max(o.rim, bump(e, 0.98, 0.07));
    o.height += 0.010 * dome(e) + 0.0020 * smoothstep(1.0, 0.8, e) * (noise(p * 330.0 + float(i) * 9.0) - 0.5) * sharp;
  }
  // Ripening eggs in a row, each clear with a round nucleus.
  float arm = smoothstep(0.255, 0.275, p.x) * smoothstep(0.400, 0.388, p.x) + smoothstep(0.632, 0.644, p.x) * smoothstep(0.765, 0.745, p.x);
  float cell = (fract(p.x / 0.0205) - 0.5) * 0.0205, off = p.y + 0.36 * r;
  float ripe = arm * smoothstep(1.05, 0.85, length(vec2(cell / 0.0104, off / (0.46 * r))));
  o.height += 0.006 * ripe - 0.0045 * arm * smoothstep(0.0046, 0.0032, length(vec2(cell, off)));

  float around = p.y - r * (0.10 * sin(p.x * 31.0) + 0.20 * arm + 0.10 * smoothstep(0.40, 0.45, p.x) * smoothstep(0.64, 0.60, p.x));
  float wide = r * mix(0.74, 0.60, arm);
  o.gut = smoothstep(0.146, 0.160, p.x) * smoothstep(0.905, 0.885, p.x) * smoothstep(1.05, 0.82, abs(around) / max(wide, 1e-4)) * (1.0 - 0.85 * o.egg) * (1.0 - 0.8 * ripe);
  float speck = noise(p * vec2(380.0, 430.0)) * 0.55 + noise(p * 760.0 + 7.0) * 0.45;
  o.height += o.gut * sharp * 0.0026 * speck;
  o.height -= o.gut * 0.003 * exp(-pow((around - 0.10 * r * sin(p.x * 74.0)) / (0.055 * r + 1e-4), 2.0));
  o.height += sharp * 0.0016 * (noise(p * vec2(240.0, 420.0) + 40.0) - 0.5) * body;
  o.height -= 0.010 * exp(-pow((p.x - 0.5) / 0.0035, 2.0)) * smoothstep(-0.55, -0.98, v);
  return o;
}
void main() {
  vec2 left = vec2(-dir.y, dir.x), toward = vec2(-dot(LIGHT, dir), dot(LIGHT, left));
  float far = (q.x < 0.0 ? length(q) : q.x > 1.0 ? length(q - vec2(1, 0)) : abs(q.y)) - r;
  float dot_ = length(fwidth(q)) * 0.7, skin = smoothstep(0.6, -0.6, far / dot_);

  // Water climbs the body and bends light around it.
  vec2 out_ = q.x < 0.0 ? normalize(q) : q.x > 1.0 ? normalize(q - vec2(1, 0)) : vec2(0, sign(q.y));
  float film = exp(-max(far, 0.0) / 0.0085) * smoothstep(0.034, 0.018, far), side = dot(out_, toward);
  vec4 around = side > 0.0 ? vec4(vec3(1.0, 1.0, 0.97), 0.50 * side * film) : vec4(vec3(0.10, 0.10, 0.08), -0.50 * side * film);
  around = mix(around, vec4(0.10, 0.10, 0.08, 1), 0.26 * exp(-max(far, 0.0) / 0.004));
  if (skin <= 0.0) { color = around; return; }

  float sharp = smoothstep(0.0042, 0.0012, dot_), reach = max(0.0011, 0.6 * dot_);
  Inside o = inside(q, sharp);
  float slope = (inside(q - toward * reach, sharp).height - inside(q + toward * reach, sharp).height) / (2.0 * reach);
  float v = clamp((q.x < 0.0 ? length(q) : abs(q.y)) / max(r, 1e-4), 0.0, 1.0), thick = dome(v) * r / 0.04;
  float speck = noise(q * vec2(380.0, 430.0)) * 0.55 + noise(q * 760.0 + 7.0) * 0.45;
  float patchy = 0.62 + 0.76 * (0.6 * noise(q * vec2(38.0, 70.0)) + 0.4 * noise(q * vec2(110.0, 150.0)));
  vec3 dim = vec3(0.17, 0.17, 0.19) * thick;
  dim += o.gut * thick * patchy * vec3(0.60, 0.68, 0.86) * mix(1.0, 0.55 + 0.9 * smoothstep(0.30, 0.75, speck), sharp);
  dim += o.egg * vec3(0.20, 0.23, 0.31) + o.rim * 0.26 * vec3(1.0, 1.0, 1.05) + o.gland * vec3(0.10, 0.11, 0.13);
  dim += 0.62 * smoothstep(0.80, 1.0, v) * smoothstep(0.0, 0.010, r);
  dim -= 0.16 * bump(v, 0.84, 0.05) * smoothstep(0.004, 0.012, r);
  float ring = sin(q.x * 6283.0 / 2.6) * smoothstep(0.0012, 0.0005, dot_) * smoothstep(0.55, 0.95, v) * 0.05;
  vec3 c = agar(at) * exp(-dim) * (1.0 + clamp(-0.55 * slope, -0.42, 0.42) + ring);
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
  const ground = program(FULL, GROUND), track = program(TRACK_VERTEX, TRACK_PIXEL), skin = program(WORM_VERTEX, WORM_PIXEL), over = program(FULL, OVER);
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
      const lit = -0.6 * lx + 0.8 * ly, strong = Math.min(1, i / 300, ((n - i) / 22) ** 2) * Math.min(...straight.slice(Math.max(0, i - 4), i + 5));
      for (const v of [-1, 1]) { d[o++] = p[0] + wide * v * lx; d[o++] = p[1] + wide * v * ly; d[o++] = v; d[o++] = lit; d[o++] = strong; }
    });
    path.send(2 * n);
    return 2 * n;
  }
  function use({ p, at }) { gl.useProgram(p); if (at.cam) gl.uniform2f(at.cam, ...cam); if (at.field) gl.uniform1f(at.field, field); return at; }

  const spots = new Float32Array(MARKS * 4), kinds = new Float32Array(MARKS);
  function light(at, marks) {
    marks.forEach((m, i) => { spots.set([m.x, m.y, m.sigma ?? 0, m.kind ? 0.62 * Math.min(1, m.peak / m.full) : 0], 4 * i); kinds[i] = m.kind; });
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
      field *= (want / field) ** Math.min(1, dt * 10);
      const off = [mid[0] - cam[0], mid[1] - cam[1]], far = Math.hypot(...off), slack = Math.max(0, field - 0.9) * 0.17;
      if (far > slack) for (const k of [0, 1]) cam[k] += off[k] * (1 - slack / far) * Math.min(1, dt * 3 * Math.sqrt(speed));
      // Zoomed out, the plate stays in the middle instead of the worm.
      const out = Math.hypot(...cam), room = Math.max(0, WHOLE / 2 - field / 2);
      if (out > room) for (const k of [0, 1]) cam[k] *= room / out;

      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.disable(gl.BLEND);
      let at = use(ground);
      light(at, marks);
      gl.bindVertexArray(blank); gl.drawArrays(gl.TRIANGLES, 0, 3);

      gl.enable(gl.BLEND);
      if (trail.length > 2) { gl.blendFunc(gl.DST_COLOR, gl.SRC_COLOR); use(track); gl.drawArrays(gl.TRIANGLE_STRIP, 0, groove()); }

      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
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
