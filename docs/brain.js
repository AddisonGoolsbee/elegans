const U = 100, SPINE = 160, LINKS = 25;
export const KINDS = ["Senses", "In between", "Moves muscles", "Throat"];
const COLORS = [[1, 0.757, 0.302], [0.373, 0.69, 1], [1, 0.435, 0.38], [0.718, 0.58, 0.941]];
export function girth(s) {
  const nose = Math.sqrt(Math.max(0, 1 - Math.max(0, 1 - s / 0.014) ** 2)), head = 0.3 + 0.7 * Math.min(1, s / 0.3) ** 0.75;
  return nose * head * Math.min(1, (1 - s) * 3.1) ** 0.85;
}
const FAR = 134.3;
const mix = (a, b, t) => a + (b - a) * t;

const COMMON = `
uniform sampler2D spine, state;
uniform float morph, time, chosen, near, away, skin, wiring, muscles, cells;
uniform vec2 res;
vec3 bend(vec3 p) {
  float s = clamp(p.x, 0., 1.), f = s * ${SPINE - 1}., i = min(floor(f), ${SPINE - 2}.);
  vec4 q = mix(texelFetch(spine, ivec2(i, 0), 0), texelFetch(spine, ivec2(i + 1., 0), 0), f - i);
  vec2 t = normalize(q.zw), v = q.xy + p.y * vec2(-t.y, t.x) + t * (s - p.x) * ${U}.;
  return vec3(v.x, -p.z, -v.y);
}
vec4 cell(float i) { return texelFetch(state, ivec2(i, 0), 0); }
vec3 tint(float k) { return k < .5 ? vec3(${COLORS[0]}) : k < 1.5 ? vec3(${COLORS[1]}) : k < 2.5 ? vec3(${COLORS[2]}) : vec3(${COLORS[3]}); }
float haze(float w) { return clamp(1.25 - w / 190., .3, 1.); }
`;

const WIRE = `
attribute vec3 a, b, la, lb, info;
attribute float w;
varying vec3 color;
varying float side, light, along, pulse, wide;
vec4 seen(float x) { return projectionMatrix * viewMatrix * vec4(mix(bend(mix(a, b, x)), mix(la, lb, x), morph), 1.); }
void main() {
  float x = position.x, e = min(x + STEP, 1.), o = e - STEP;
  vec4 c = seen(x), p = seen(o), q = seen(e);
  vec4 A = cell(info.x), B = cell(info.y);
  vec2 d = (q.xy / q.w - p.xy / p.w) * res;
  d /= max(length(d), .001);
  float real = w * THIN * mix(near, 1., morph) * projectionMatrix[1][1] * res.y * .5 / c.w;
  wide = max(real, 1.1) + 1.;
  c.xy += vec2(-d.y, d.x) * position.y * wide / res * c.w;
  gl_Position = min(p.w, q.w) < .5 ? vec4(2., 2., 2., 1.) : c;
  side = position.y; along = position.x; color = tint(info.z);
  #ifdef EDGE
    float mine = max(A.b, B.b), size = clamp(w, 0., 1.);
    light = A.a * B.a * mix(.3 * morph * (.1 + A.r + 2. * A.g) * (.25 + size), mine * (.3 + .4 * size), chosen);
    pulse = mix(A.g * morph, mine, chosen);
  #else
    float mine = mix(1., .16 + A.b, chosen);
    light = A.a * mine * min(1., real / 1.1 + .75) * (.26 + .5 * A.r + .7 * A.g + .4 * A.b * chosen) * (1. - morph);
    pulse = 0.;
  #endif
  light *= haze(c.w) * mix(wiring, 1., morph);
}`;
const WIRE_PIXEL = `
varying vec3 color;
varying float side, light, along, pulse, wide;
uniform float time;
void main() {
  float soft = clamp((1. - abs(side)) * wide, 0., 1.);
  float beat = pow(max(0., 1. - 6. * abs(fract(along - time * .7) - .5)), 2.) * pulse;
  gl_FragColor = vec4(color * soft * light * (1. + 3. * beat), 1.);
}`;

const NODE = `
attribute vec3 a, la, info;
varying vec2 uvs;
varying vec3 color;
varying vec4 cellv;
varying float px, far;
void main() {
  vec4 c = projectionMatrix * viewMatrix * vec4(mix(bend(a), la, morph), 1.);
  cellv = cell(info.x); color = tint(info.z);
  float tidy = max(.72 * projectionMatrix[1][1] * res.y * .5 / c.w, 3.2);
  float real = 3.8 * pow(near, -.38) * clamp(info.y * 4., .8, 1.5) * clamp(away / c.w, .6, 1.6);
  px = mix(real * cells, tidy, morph) * (1. + .35 * cellv.b);
  #ifdef HALO
    px *= 3.4;
  #endif
  c.xy += position.xy * 2. * px / res * c.w;
  gl_Position = c; uvs = position.xy; far = haze(c.w);
}`;
const NODE_PIXEL = `
uniform float chosen;
varying vec2 uvs;
varying vec3 color;
varying vec4 cellv;
varying float px, far;
void main() {
  float d = length(uvs);
  #ifdef HALO
    float g = max(0., 1. - d);
    gl_FragColor = vec4(color * g * g * (.08 * cellv.r + .7 * cellv.g + .5 * cellv.b) * cellv.a * far, 1.);
  #else
    if (d > 1.) discard;
    float z = sqrt(1. - d * d), lit = .62 + .38 * dot(vec3(uvs, z), normalize(vec3(-.4, .6, .7)));
    vec3 c = color * lit * mix(.26, 1., clamp(cellv.r + .8 * cellv.g, 0., 1.)) + vec3(.35) * cellv.g;
    c *= mix(1., mix(.45, 1.15, cellv.b), chosen) * mix(.55, 1., far);
    if (cellv.a < .5) c = d > .72 ? vec3(.6) : vec3(.06);
    if (cellv.b > .5 && d > .8) c = vec3(1.);
    gl_FragColor = vec4(c, 1.);
  #endif
}`;

const SKIN = `
attribute vec3 tube;
varying float rim, s, phi;
void main() {
  float r = tube.z;
  vec3 p = bend(vec3(tube.x, r * cos(tube.y), r * sin(tube.y)));
  vec3 n = normalize(bend(vec3(tube.x, cos(tube.y), sin(tube.y))) - bend(vec3(tube.x, 0., 0.)));
  vec4 v = viewMatrix * vec4(p, 1.);
  rim = 1. - abs(dot(normalize(v.xyz), normalize((viewMatrix * vec4(n, 0.)).xyz)));
  s = tube.x; phi = tube.y;
  gl_Position = projectionMatrix * v;
}`;
const SKIN_PIXEL = `
uniform sampler2D pull;
uniform float morph, glow, skin, muscles;
uniform vec3 color;
varying float rim, s, phi;
void main() {
  vec3 c = color * (.035 + .55 * pow(rim, 3.)) * glow * smoothstep(0., .012, min(s, 1. - s)) * LAYER;
  #ifdef MUSCLE
    float back = cos(phi), edge = smoothstep(.45, .6, abs(back)) * smoothstep(.0, .12, abs(sin(phi)));
    float f = clamp(s * 24. - .5, 0., 23.), i = min(floor(f), 22.);
    float on = mix(texelFetch(pull, ivec2(i, back > 0. ? 0 : 1), 0).r, texelFetch(pull, ivec2(i + 1., back > 0. ? 0 : 1), 0).r, f - i);
    float cell = smoothstep(0., .12, .5 - abs(fract(s * 24.) - .5));
    c += vec3(1., .435, .38) * edge * (.03 + .05 * cell + .3 * on) * muscles;
  #endif
  gl_FragColor = vec4(c * (1. - morph), 1.);
}`;

export function brainView(T, canvas, labels, neurons, kindOf, shape, wires) {
  const N = neurons.length;
  const gl = new T.WebGLRenderer({ canvas, antialias: true });
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(32, 1, 0.5, 1000), controls = new T.OrbitControls(camera, canvas);
  Object.assign(controls, { zoomToCursor: true, enableDamping: true, dampingFactor: 0.12, minDistance: 6, rotateSpeed: 0.7 });

  const texture = (w, h) => new T.DataTexture(new Float32Array(4 * w * h), w, h, T.RGBAFormat, T.FloatType);
  const spine = texture(SPINE, 1), state = texture(N, 1), pull = texture(24, 2);
  const uniforms = { spine: { value: spine }, state: { value: state }, pull: { value: pull }, morph: { value: 0 }, time: { value: 0 }, chosen: { value: 0 }, near: { value: 1 }, away: { value: 1 }, skin: { value: 1 }, wiring: { value: 1 }, muscles: { value: 1 }, cells: { value: 1 }, res: { value: new T.Vector2() } };

  const flat = (p) => [p[0] / 1e4, (p[1] / 1e4) * U, (p[2] / 1e4) * U];
  const soma = shape.map((c) => flat(c.soma));

  // Network view: one slab of neurons per stage, from sensing to muscle.
  const depth = (i) => (kindOf[i] !== 1 ? null : /Layer 3|Category/.test(neurons[i].kind) ? 0 : /Layer 2/.test(neurons[i].kind) ? 1 : 2);
  const slabs = [
    { x: -44, wide: 8, has: (i) => kindOf[i] === 0 },
    { x: -15, wide: 6, has: (i) => depth(i) === 0 },
    { x: 0, wide: 6, has: (i) => depth(i) === 1 },
    { x: 15, wide: 6, has: (i) => depth(i) === 2 },
    { x: 44, wide: 10, has: (i) => kindOf[i] === 2 },
    { x: 0, y: -23, wide: 10, has: (i) => kindOf[i] === 3 },
  ];
  const spot = [];
  for (const slab of slabs) {
    const list = [...soma.keys()].filter(slab.has).sort((a, b) => soma[a][0] - soma[b][0]), rows = Math.ceil(list.length / slab.wide);
    list.forEach((n, i) => (spot[n] = [slab.x, (slab.y ?? 0) + ((rows - 1) / 2 - Math.floor(i / slab.wide)) * 2.7, ((i % slab.wide) - (slab.wide - 1) / 2) * 2.7]));
    slab.top = (slab.y ?? 0) + ((rows - 1) / 2) * 2.7 + 3;
  }

  const quad = (corners, rows, extra) => {
    const g = new T.InstancedBufferGeometry();
    g.setAttribute("position", new T.BufferAttribute(new Float32Array(corners), 3));
    g.setIndex(Array.from({ length: corners.length / 6 - 1 }, (_, k) => [0, 1, 2, 2, 1, 3].map((v) => v + 2 * k)).flat());
    for (const [name, size, get] of extra) g.setAttribute(name, new T.InstancedBufferAttribute(new Float32Array(rows.flatMap(get)), size));
    g.instanceCount = rows.length;
    return g;
  };
  const material = (vertexShader, fragmentShader, o = {}) => new T.ShaderMaterial({ vertexShader: COMMON + vertexShader, fragmentShader, uniforms: { ...uniforms, ...o.uniforms }, defines: o.defines ?? {}, transparent: !o.solid, depthWrite: !!o.solid, blending: o.solid ? T.NormalBlending : o.keep ? T.CustomBlending : T.AdditiveBlending, ...(o.keep && { blendEquation: T.MaxEquation, blendSrc: T.OneFactor, blendDst: T.OneFactor }), side: T.DoubleSide });
  const add = (geometry, mat, order) => { const m = new T.Mesh(geometry, mat); m.frustumCulled = false; m.renderOrder = order; scene.add(m); return mat; };
  const DISK = [-1, -1, 0, 1, -1, 0, -1, 1, 0, 1, 1, 0];
  const ribbon = (n) => Array.from({ length: n + 1 }, (_, k) => [k / n, -1, 0, k / n, 1, 0]).flat();

  const threads = shape.flatMap((c, i) => c.lines.flatMap((l) => {
    const out = [];
    for (let k = 3; k < l.length; k += 3) out.push({ i, a: flat(l.slice(k - 3, k)), b: flat(l.slice(k, k + 3)) });
    return out;
  }));
  const one = (get) => (r) => [get(r)];
  add(quad(ribbon(1), threads, [["a", 3, (r) => r.a], ["b", 3, (r) => r.b], ["la", 3, (r) => spot[r.i]], ["lb", 3, (r) => spot[r.i]], ["info", 3, (r) => [r.i, r.i, kindOf[r.i]]], ["w", 1, one(() => 0.07)]]), material(WIRE, WIRE_PIXEL, { defines: { STEP: "1.", THIN: "1." }, keep: true }), 1);
  const links = add(quad(ribbon(14), wires, [["a", 3, (r) => soma[r[0]]], ["b", 3, (r) => soma[r[1]]], ["la", 3, (r) => spot[r[0]]], ["lb", 3, (r) => spot[r[1]]], ["info", 3, (r) => [r[0], r[1], kindOf[r[0]]]], ["w", 1, one((r) => Math.min(1, r[2] / 20) * 0.2)]]), material(WIRE, WIRE_PIXEL, { defines: { EDGE: 1, THIN: "mix(.35, 1., morph)", STEP: (1 / 14).toFixed(4) }, keep: true }), 0);
  const nodes = quad(DISK, [...soma.keys()], [["a", 3, (i) => soma[i]], ["la", 3, (i) => spot[i]], ["info", 3, (i) => [i, Math.max(0.2, (shape[i].soma[3] / 1e4) * U), kindOf[i]]]]);
  add(nodes, material(NODE, NODE_PIXEL, { solid: true }), -1);
  add(nodes, material(NODE, NODE_PIXEL, { defines: { HALO: 1 } }), 2);

  const tube = (from, to, rings, radius) => {
    const v = [], index = [], around = 40;
    for (let i = 0; i <= rings; i++) for (let j = 0; j <= around; j++) {
      const s = mix(from, to, i / rings);
      v.push(s, (j / around) * 2 * Math.PI, radius(s) * U);
      if (i < rings && j < around) { const k = i * (around + 1) + j; index.push(k, k + 1, k + around + 1, k + 1, k + around + 2, k + around + 1); }
    }
    const g = new T.BufferGeometry(), at = new T.BufferAttribute(new Float32Array(v), 3);
    g.setAttribute("tube", at); g.setAttribute("position", at); g.setIndex(index);
    return g;
  };
  const beat = { value: 1 }, bump = (s, at, wide) => Math.exp(-(((s - at) / wide) ** 2));
  add(tube(0, 1, 200, (s) => 0.04 * girth(s)), material(SKIN, SKIN_PIXEL, { defines: { MUSCLE: 1, LAYER: "skin" }, uniforms: { color: { value: new T.Vector3(0.62, 0.68, 0.72) }, glow: { value: 1 } } }), 3);
  add(tube(0.004, 0.142, 60, (s) => 0.0042 + 0.0095 * bump(s, 0.078, 0.014) + 0.012 * bump(s, 0.13, 0.011)), material(SKIN, SKIN_PIXEL, { defines: { LAYER: "muscles" }, uniforms: { color: { value: new T.Vector3(...COLORS[3]) }, glow: beat } }), 3);
  add(tube(0.145, 0.95, 90, (s) => 0.017 * girth(s)), material(SKIN, SKIN_PIXEL, { defines: { LAYER: "skin" }, uniforms: { color: { value: new T.Vector3(0.45, 0.42, 0.3) }, glow: { value: 0.5 } } }), 3);

  const VIEWS = { worm: { eye: [14, 100, 88], look: [0, 0, 0], morph: 0 }, layers: { eye: [-78, 42, 112], look: [-1, -4, 0], morph: 1 } };
  let view = VIEWS.layers, focus = 0.5, wide = 9, far = 0, left = 0, homing = false, steered = 0, dragging = false, move = 1, from = null, heading = null, w = 1, h = 1, narrow = 1;
  const eye = (v) => new T.Vector3(...v.eye).multiplyScalar(narrow);
  function fit() {
    w = canvas.clientWidth; h = canvas.clientHeight;
    gl.setPixelRatio(Math.min(devicePixelRatio || 1, 2)); gl.setSize(w, h, false);
    uniforms.res.value.set(w, h);
    camera.aspect = w / h; camera.updateProjectionMatrix();
    narrow = Math.max(1, 1.35 / camera.aspect); controls.maxDistance = 160 * narrow;
  }
  function show(name, now) {
    view = VIEWS[name]; fit(); move = now ? 1 : 0; left = 0; homing = false; focus = 0.5; wide = 9; far = full();
    from = { eye: camera.position.clone(), look: controls.target.clone(), morph: uniforms.morph.value };
    if (now) { camera.position.copy(eye(view)); controls.target.set(...view.look); uniforms.morph.value = view.morph; }
  }
  const settle = () => { if (move < 1) { move = 1; uniforms.morph.value = view.morph; } };
  controls.addEventListener("start", () => { settle(); homing = false; dragging = true; });
  controls.addEventListener("end", () => { dragging = false; steered = 0.5; });
  const grip = new T.Vector3(), ray = new T.Vector3(), shift = new T.Vector3();
  // The spot under the pointer stays there while zooming. On the worm, its depth is the worm's.
  function grab(x, y) {
    let near = 30;
    grip.copy(controls.target);
    if (!view.morph) for (let n = 0; n < 4 * SPINE; n += 4) {
      const [a, b] = project(ray.set(sp[n], 0, -sp[n + 1])), d = Math.hypot(a - x, b - y);
      if (d < near) { near = d; grip.copy(ray); }
    }
    const depth = grip.sub(camera.position).dot(camera.getWorldDirection(ray));
    grip.set((2 * x) / w - 1, 1 - (2 * y) / h, 0.5).unproject(camera).sub(camera.position);
    grip.multiplyScalar(depth / grip.dot(ray)).add(camera.position);
  }
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault(); e.stopImmediatePropagation(); settle();
    const r = canvas.getBoundingClientRect();
    grab(e.clientX - r.left, e.clientY - r.top);
    left += Math.max(-60, Math.min(60, e.deltaY)) * 0.006;
    homing = e.deltaY > 0 && far > 0.97 * full();
  }, { capture: true, passive: false });
  const full = () => Math.hypot(...view.eye.map((v, k) => v * narrow - view.look[k]));
  function glide(by) { camera.position.add(by); controls.target.add(by); }
  function zoom(dt) {
    const was = camera.position.distanceTo(controls.target), part = left * Math.min(1, dt * 14);
    left -= part;
    const by = Math.max(controls.minDistance, Math.min(controls.maxDistance, was * Math.exp(part))) / was;
    camera.position.sub(grip).multiplyScalar(by).add(grip); controls.target.sub(grip).multiplyScalar(by).add(grip);
    const at = was * by;
    // Zooming out brings the whole worm back to the middle.
    const back = homing ? Math.min(1, dt * 6) : at > far ? Math.min(1, (at - far) / Math.max(full() - far, at - far)) : 0;
    if (back) glide(shift.set(...view.look).sub(controls.target).multiplyScalar(back));
    if (Math.abs(part) > 1e-4 || homing) steered = 0.5;
    far = at; steered -= dt;
  }
  new ResizeObserver(fit).observe(canvas);
  fit(); show("layers", true);

  const sp = spine.image.data, slow = new Float32Array(N), places = soma.map(() => new T.Vector3()), point = new T.Vector3();
  const layers = { skin: true, wiring: true, muscles: true, cells: true };
  // The model holds still on a copy of the body until it is let go, then catches up with the live one.
  const stuck = new Float32Array(4 * SPINE);
  let held = null, caught = 1;
  function freeze(on) {
    if (on) held = "next";
    else { held = null; caught = 0; stuck.set(sp); }
  }
  // The stretch of worm in view is what stays put while it crawls.
  function middle() {
    const m = [0, 0, 0, 0];
    let total = 0;
    for (let n = 0; n < SPINE; n++) {
      const weight = Math.exp(-(((n / (SPINE - 1) - focus) / wide) ** 2));
      for (let k = 0; k < 4; k++) m[k] += sp[4 * n + k] * weight;
      total += weight;
    }
    return m.map((v) => v / total);
  }
  function seen() {
    let near = Infinity, at = 0;
    for (let n = 0; n < SPINE; n++) { const d = Math.hypot(sp[4 * n] - controls.target.x, controls.target.y, sp[4 * n + 1] + controls.target.z); if (d < near) { near = d; at = n / (SPINE - 1); } }
    return at;
  }
  function pose(live, dt) {
    const facing = seen();
    if (held === "next") held = live.slice();
    const body = held ?? live;
    const at = (i, k) => body[2 * Math.max(0, Math.min(LINKS, i)) + k];
    for (let n = 0; n < SPINE; n++) {
      const f = (n / (SPINE - 1)) * LINKS, i = Math.min(LINKS - 1, Math.floor(f)), t = f - i, v = [0, 0, 0, 0];
      for (let k = 0; k < 2; k++) {
        const [a, b, c, d] = [at(i - 1, k), at(i, k), at(i + 1, k), at(i + 2, k)];
        v[k] = b + 0.5 * t * (c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a)));
        v[k + 2] = -0.5 * (c - a + 2 * t * (2 * a - 5 * b + 4 * c - d) + 3 * t * t * (3 * (b - c) + d - a));
      }
      const r = Math.hypot(v[2], v[3]);
      sp.set([v[0], v[1], v[2] / r, v[3] / r], 4 * n);
    }
    const old = move === 1 && !view.morph && (dragging || steered > 0) && middle();
    if (old) { focus = facing; wide = Math.max(0.1, (far / narrow / 90) ** 3); }
    const [cx, cy, hx, hy] = middle();
    const want = Math.atan2(hy, hx);
    if (heading === null) heading = want;
    else if (!held) heading += Math.atan2(Math.sin(want - heading), Math.cos(want - heading)) * Math.min(1, dt * 3);
    const c = Math.cos(heading), s = Math.sin(heading);
    if (old) {
      const x = (old[0] - cx) * U, y = (old[1] - cy) * U;
      shift.set(c * x + s * y, 0, s * x - c * y);
      glide(shift); grip.add(shift);
      for (let n = 0; n < 4 * SPINE; n += 4) { stuck[n] += shift.x; stuck[n + 1] -= shift.z; }
    }
    for (let n = 0; n < 4 * SPINE; n += 4) {
      const x = (sp[n] - cx) * U, y = (sp[n + 1] - cy) * U, tx = sp[n + 2], ty = sp[n + 3];
      sp[n] = c * x + s * y; sp[n + 1] = c * y - s * x; sp[n + 2] = c * tx + s * ty; sp[n + 3] = c * ty - s * tx;
    }
    if (caught < 1) {
      caught = Math.min(1, caught + dt / 0.6);
      const e = caught * caught * (3 - 2 * caught);
      for (let n = 0; n < 4 * SPINE; n++) sp[n] = mix(stuck[n], sp[n], e);
    }
    spine.needsUpdate = true;
  }
  function place(i) {
    const [s, back, left] = soma[i], n = 4 * Math.round(s * (SPINE - 1)), m = uniforms.morph.value, q = spot[i];
    return places[i].set(mix(sp[n] - back * sp[n + 3], q[0], m), mix(-left, q[1], m), mix(-(sp[n + 1] + back * sp[n + 2]), q[2], m));
  }
  function project(v) { point.copy(v).project(camera); return [(point.x + 1) * w / 2, (1 - point.y) * h / 2, point.z]; }

  const tags = [];
  function tag(list) {
    while (tags.length < list.length) { const d = document.createElement("div"); labels.append(d); tags.push(d); }
    const used = [];
    tags.forEach((d, k) => {
      const t = list[k];
      d.hidden = !t;
      if (!t) return;
      let [x, y, z] = project(t.at);
      d.hidden = z > 1;
      if (d.innerHTML !== t.html) d.innerHTML = t.html;
      d.style.setProperty("--c", t.kind === undefined ? "var(--ink)" : `var(--k${t.kind})`);
      const wide = d.offsetWidth;
      x = t.middle ? x - wide / 2 : x + 14; y -= 10;
      x = Math.max(8, Math.min(w - wide - 8, x));
      while (used.some((u) => Math.abs(u[1] - y) < 20 && x < u[0] + u[2] + 8 && u[0] < x + wide + 8)) y -= 20;
      used.push([x, y, wide]);
      d.style.transform = `translate(${x}px, ${y}px)`;
    });
  }

  return {
    show, freeze, layers,
    pick(x, y, near) {
      let best = -1;
      if (!view.morph && !layers.cells) return best;
      for (let i = 0; i < N; i++) { const [a, b, z] = project(places[i]), d = Math.hypot(a - x, b - y); if (z < 1 && d < near) { near = d; best = i; } }
      return best;
    },
    draw({ body, fire, muscle, throat, dead, picked, tags: list, dt, time }) {
      if (move < 1) {
        move = Math.min(1, move + dt / 1.1);
        const e = move < 0.5 ? 4 * move ** 3 : 1 - (2 - 2 * move) ** 3 / 2;
        camera.position.lerpVectors(from.eye, eye(view), e); controls.target.lerpVectors(from.look, point.set(...view.look), e);
        uniforms.morph.value = mix(from.morph, view.morph, e);
      }
      if (move === 1) zoom(dt);
      uniforms.away.value = camera.position.distanceTo(controls.target); uniforms.near.value = Math.min(1, uniforms.away.value / narrow / FAR);
      for (const k in layers) uniforms[k].value += (layers[k] - uniforms[k].value) * Math.min(1, dt * 10);
      pose(body, dt);
      const st = state.image.data;
      for (let i = 0; i < N; i++) {
        const on = dead.has(i) ? 0 : fire[i];
        slow[i] += (on - slow[i]) * Math.min(1, dt * 0.8);
        st.set([on, Math.min(1, Math.max(0, on - slow[i]) * 1.6), picked.has(i) ? 1 : 0, dead.has(i) ? 0 : 1], 4 * i);
      }
      state.needsUpdate = true;
      for (let i = 0; i < 24; i++) {
        const back = (muscle[i] + muscle[24 + i]) / 2, belly = i < 23 ? (muscle[48 + i] + muscle[71 + i]) / 2 : muscle[71 + i];
        pull.image.data[4 * i] = Math.max(0, back - belly); pull.image.data[4 * (24 + i)] = Math.max(0, belly - back);
      }
      pull.needsUpdate = true;
      beat.value = 1 + 0.8 * throat * Math.max(0, Math.sin(time * 6.28 * 5 * throat));
      uniforms.time.value = time % 1000; uniforms.chosen.value += ((picked.size ? 1 : 0) - uniforms.chosen.value) * Math.min(1, dt * 8);
      links.blendEquation = picked.size ? T.MaxEquation : T.AddEquation;
      controls.update();
      for (let i = 0; i < N; i++) place(i);
      gl.render(scene, camera);
      const heads = view.morph && move === 1 ? [[0, 0], [2, 1], [4, 2], [5, 3]].map(([k, kind]) => ({ at: new T.Vector3(slabs[k].x, slabs[k].top, 0), html: KINDS[kind], kind, middle: true })) : [];
      tag([...heads, ...(view.morph || layers.cells ? list : []).map((t) => ({ ...t, at: places[t.i], kind: kindOf[t.i] }))]);
    },
  };
}
