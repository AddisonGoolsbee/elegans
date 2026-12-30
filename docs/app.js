const $ = (id) => document.getElementById(id);
const local = location.hostname === "localhost";
const get = (u) => fetch(u).then((r) => (r.ok ? r : Promise.reject(new Error(`${u}: ${r.status}`))));
async function fetchBrain(name) {
  const b = await get("live/brain/" + name).then((r) => r.arrayBuffer()), n = new Uint32Array(b, 0, 1)[0];
  return { generations: [...new Uint32Array(b, 4, n)], genes: b.slice(4 + 4 * n) };
}
let live = local && (await get("live/list").then((r) => r.json()));
const [wasm, brain, info] = await Promise.all([
  WebAssembly.instantiateStreaming(get("worm.wasm")),
  get("data/brain.json").then((r) => r.json()),
  local
    ? fetchBrain(live.brains[0].name).then((b) => ({ ...b, chemicals: live.chemicals }))
    : Promise.all([get("data/worm.json").then((r) => r.json()), get("data/worm.bin").then((r) => r.arrayBuffer())]).then(([i, genes]) => ({ ...i, genes })),
]);
const W = wasm.instance.exports;
const seed = () => (Math.random() * 2 ** 31) | 0;
const stage = W.stage_new(seed());
const nGenes = W.stage_gene_count(stage);
const N = brain.neurons.length, M = brain.muscles.length, LINKS = 25;
const SENSES = ["Salt rising", "Salt falling", "Food smell rising", "Food smell falling", "Food smell", "Repellent, head", "Repellent, tail", "Warming", "Oxygen", "Oxygen dropping", "Nose touch", "Head touch", "Tail touch", "Bacteria underfoot", "Swallowing", "Body stretch", "Gut clock", "Hunger", "Fullness"];
const parts = [["base", 4], ["body", 2 * (LINKS + 1)], ["bend", LINKS - 1], ["fire", N], ["muscle", M], ["sense", SENSES.length], ["chem", info.chemicals.length], ["organ", 3]];
const DT = 0.01;

function look() {
  const at = W.stage_look(stage) / 4, all = new Float32Array(W.memory.buffer), o = {};
  let i = at;
  for (const [k, n] of parts) { o[k] = all.subarray(i, i + n); i += n; }
  return o;
}

function think(stageIndex) {
  new Float32Array(W.memory.buffer, W.stage_genes(stage), nGenes).set(new Float32Array(info.genes, stageIndex * nGenes * 4, nGenes));
  W.stage_think(stage);
  $("genv").textContent = info.generations[stageIndex];
}

// Dish
const dish = $("dish"), g = dish.getContext("2d");
let w, h, zoom, cam = [0, 0], marks = [], trail = [], paused = false, speed = 1, flooded = false, heated = false;
function size() {
  const r = devicePixelRatio || 1;
  w = dish.clientWidth; h = dish.clientHeight;
  dish.width = w * r; dish.height = h * r;
  g.setTransform(r, 0, 0, r, 0, 0);
  zoom = Math.min(w / 5.5, h / 3.2);
  $("scale").firstElementChild.style.width = zoom + "px";
}
const X = (x) => (x - cam[0]) * zoom + w / 2, Y = (y) => h / 2 - (y - cam[1]) * zoom;

const grain = document.createElement("canvas");
grain.width = grain.height = 256;
{
  const c = grain.getContext("2d"), im = c.createImageData(256, 256);
  for (let i = 0; i < im.data.length; i += 4) { const v = 120 + 130 * Math.random(); im.data.set([v, v, v, 26], i); }
  c.putImageData(im, 0, 0);
}

const girth = (s) => Math.sqrt(Math.min(1, (s + 0.02) * 9)) * Math.pow(Math.min(1, (1.02 - s) * 3.2), 0.8);

function outline(pts, k) {
  const a = [], b = [];
  pts.forEach((p, i) => {
    const q = pts[Math.min(i + 1, pts.length - 1)], o = pts[Math.max(i - 1, 0)];
    const t = Math.atan2(o[1] - q[1], o[0] - q[0]), r = 0.04 * girth(i / (pts.length - 1)) * k * zoom;
    a.push([p[0] - r * Math.sin(t), p[1] + r * Math.cos(t)]);
    b.unshift([p[0] + r * Math.sin(t), p[1] - r * Math.cos(t)]);
  });
  const all = [...a, ...b], mid = (p, q) => [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2];
  g.beginPath();
  g.moveTo(...mid(all[0], all.at(-1)));
  all.forEach((p, i) => g.quadraticCurveTo(...p, ...mid(p, all[(i + 1) % all.length])));
  g.closePath();
}

function glow(x, y, r, color) {
  const q = g.createRadialGradient(X(x), Y(y), 0, X(x), Y(y), r * zoom);
  q.addColorStop(0, color + "90"); q.addColorStop(0.5, color + "38"); q.addColorStop(1, color + "00");
  g.fillStyle = q;
  g.fillRect(X(x) - r * zoom, Y(y) - r * zoom, 2 * r * zoom, 2 * r * zoom);
}

function drawDish(o) {
  g.fillStyle = flooded ? "#c9d8dc" : "#d9dad2";
  g.fillRect(0, 0, w, h);
  if (heated) {
    const q = g.createLinearGradient(0, 0, w, 0);
    q.addColorStop(0, "#e0703000"); q.addColorStop(1, "#e0703060");
    g.fillStyle = q; g.fillRect(0, 0, w, h);
  }
  g.save();
  const s = zoom / 180, step = 256 * s, ox = ((-cam[0] * zoom) % step + step) % step, oy = ((cam[1] * zoom) % step + step) % step;
  g.translate(ox - step, oy - step); g.scale(s, s);
  g.fillStyle = g.createPattern(grain, "repeat"); g.fillRect(0, 0, w / s + 512, h / s + 512);
  g.restore();
  g.strokeStyle = "#8d9086"; g.lineWidth = 0.6 * zoom;
  g.beginPath(); g.arc(X(0), Y(0), 26.3 * zoom, 0, 7); g.stroke();
  for (const m of marks) {
    if (m.kind === 0) {
      g.fillStyle = "#b9b28399"; g.beginPath(); g.arc(X(m.x), Y(m.y), 1.2 * zoom, 0, 7); g.fill();
      g.strokeStyle = "#a39b66"; g.lineWidth = 2; g.stroke();
    } else glow(m.x, m.y, m.kind === 1 ? 5 : 1.8, m.kind === 1 ? "#2a78d6" : "#a02c5a");
    g.fillStyle = "#2b2d28"; g.font = "600 14px system-ui"; g.textAlign = "center";
    g.fillText(["Food", "Salt", "Repellent"][m.kind], X(m.x), Y(m.y) + 5);
  }
  if (trail.length > 1 && !flooded) {
    g.strokeStyle = "#b4b6ab"; g.lineWidth = 0.035 * zoom; g.lineJoin = "round";
    g.beginPath(); trail.forEach((p, i) => (i ? g.lineTo(X(p[0]), Y(p[1])) : g.moveTo(X(p[0]), Y(p[1])))); g.stroke();
  }
  const pts = [];
  for (let i = 0; i <= LINKS; i++) pts.push([X(o.body[2 * i]), Y(o.body[2 * i + 1])]);
  g.save(); g.translate(2, 4); outline(pts, 1); g.fillStyle = "#3d403640"; g.fill(); g.restore();
  outline(pts, 1); g.fillStyle = "#f4f1e4"; g.fill(); g.strokeStyle = "#5d5a4b"; g.lineWidth = 1.2; g.stroke();
  const line = (a, b, width, color) => { g.strokeStyle = color; g.lineWidth = width * zoom; g.lineCap = "round"; g.beginPath(); pts.slice(a, b).forEach((p, i) => (i ? g.lineTo(...p) : g.moveTo(...p))); g.stroke(); };
  line(5, 23, 0.034, "#8f866399");
  line(1, 5, 0.016, "#6f6a5599");
  const beat = 1 + 0.25 * Math.sin(o.base[0] * 6.28 * 5 * o.organ[0]) * o.organ[0];
  g.fillStyle = "#6f6a55"; for (const [i, r] of [[3, 0.013], [5, 0.015]]) { g.beginPath(); g.arc(...pts[i], r * zoom * beat, 0, 7); g.fill(); }
  const near = marks.length && marks.at(-1);
  if (near) {
    const x = X(near.x), y = Y(near.y);
    if (x < 0 || y < 0 || x > w || y > h) {
      const t = Math.atan2(y - h / 2, x - w / 2), k = Math.min((w / 2 - 26) / Math.abs(Math.cos(t)), (h / 2 - 26) / Math.abs(Math.sin(t)));
      g.save(); g.translate(w / 2 + k * Math.cos(t), h / 2 + k * Math.sin(t)); g.rotate(t);
      g.fillStyle = "#2b2d28"; g.beginPath(); g.moveTo(12, 0); g.lineTo(-8, -9); g.lineTo(-8, 9); g.fill(); g.restore();
    }
  }
  const v = smooth, way = v > 0.05 ? "forward" : v < -0.05 ? "backward" : "still";
  $("readout").textContent = `${Math.floor(o.base[0] / 60)}:${String(Math.floor(o.base[0] % 60)).padStart(2, "0")}  ${way} ${Math.abs(v).toFixed(2)} mm/s`;
}

dish.onclick = (e) => {
  const r = dish.getBoundingClientRect();
  place(+document.querySelector("[name=tool]:checked").value, (e.clientX - r.left - w / 2) / zoom + cam[0], (h / 2 - e.clientY + r.top) / zoom + cam[1]);
};
function place(kind, x, y) {
  W.stage_place(stage, kind, x, y);
  marks.push({ kind, x, y });
  const same = marks.filter((m) => m.kind === kind);
  if (same.length > 6) marks.splice(marks.indexOf(same[0]), 1);
}
const toggle = (id, fn) => ($(id).onclick = () => { const on = $(id).getAttribute("aria-pressed") !== "true"; $(id).setAttribute("aria-pressed", on); fn(on); });
$("clear").onclick = () => { W.stage_clear(stage); marks = []; };
$("head").onclick = () => W.stage_poke(stage, 0);
$("tail").onclick = () => W.stage_poke(stage, 1);
toggle("flood", (on) => { flooded = on; W.stage_flood(stage, on ? 1 : 0); });
toggle("heat", (on) => { heated = on; W.stage_heat(stage, on ? 0.4 : 0); });
toggle("pause", (on) => (paused = on));
document.querySelectorAll("[name=speed]").forEach((e) => (e.onchange = () => (speed = +e.value)));

// Neurons
const throat = /^(I\d|M\d|MC|MI|NSM)/;
const motor = new Set(brain.neuromuscular.map((e) => brain.neurons[e[0]].class));
const sensing = /^(ASE|ASG|ASH|ASI|ASJ|ASK|ADF|ADL|AFD|AWA|AWB|AWC|AQR|PQR|URX|BAG|ALM|AVM|PLM|PVM|PVD|FLP|OLQ|OLL|IL1|IL2|CEP|ADE|PDE|PHA|PHB|PHC|URY|ALN|PLN)/;
const drives = /^(DA|DB|DD|VA|VB|VC|VD|AS|SMD|SMB|RMD|RME|RMF|RMH|SAB|SIA|SIB|SAA|URA|RIV|PDA|PDB|HSN|DVB)$/;
const kind = (n) => (throat.test(n.name) ? 3 : sensing.test(n.class) ? 0 : drives.test(n.class) ? 2 : 1);
const titles = ["Sensory neurons", "Interneurons", "Motor neurons", "Throat neurons"];
const inputs = brain.neurons.map(() => []), outputs = brain.neurons.map(() => []);
for (const [a, b, n] of brain.chemical) { outputs[a].push([b, n]); inputs[b].push([a, n]); }
for (const [a, b, n] of brain.gap) { outputs[a].push([b, n]); outputs[b].push([a, n]); }
const dead = new Set(), cells = [];
titles.forEach((t, k) => {
  const box = document.createElement("div"), title = document.createElement("b"), list = document.createElement("div");
  box.className = "group";
  brain.neurons.forEach((n, i) => {
    if (kind(n) !== k) return;
    const c = document.createElement("button");
    c.className = "cell"; c.textContent = n.name;
    c.onclick = () => silence([i], !dead.has(i));
    c.onpointerenter = c.onfocus = () => tell(i);
    c.onpointerleave = c.onblur = () => tell(-1);
    list.append(c); cells[i] = c;
  });
  title.textContent = `${t}, ${list.childElementCount}`;
  box.append(title, list); $("cells").append(box);
});
function tell(i) {
  cells.forEach((c) => c.classList.remove("to", "from"));
  if (i < 0) return;
  const n = brain.neurons[i], top = (v) => [...v].sort((a, b) => b[1] - a[1]).slice(0, 6).map((e) => brain.neurons[e[0]].name).join(", ") || "none";
  inputs[i].forEach((e) => cells[e[0]].classList.add("from"));
  outputs[i].forEach((e) => cells[e[0]].classList.add("to"));
  const signal = { ACh: "acetylcholine", Glu: "glutamate", GABA: "GABA, calms its targets", other: "other signals" }[n.transmitter];
  $("about").textContent = `${n.name}: ${signal}. Hears most from ${top(inputs[i])} (blue). Talks most to ${top(outputs[i])} (red).${motor.has(n.class) ? " Drives body muscles." : ""}`;
}
function silence(list, off) {
  for (const i of list) {
    off ? dead.add(i) : dead.delete(i);
    W.stage_alive(stage, i, off ? 0 : 1);
    cells[i].classList.toggle("dead", off); cells[i].setAttribute("aria-pressed", off);
  }
}
const byClass = (cs) => brain.neurons.flatMap((n, i) => (cs.includes(n.class) ? [i] : []));
for (const [label, cs] of [["Backing up (AVA)", ["AVA"]], ["Going forward (AVB)", ["AVB"]], ["Salt taste (ASE)", ["ASEL", "ASER"]], ["Smell (AWA, AWC)", ["AWA", "AWC"]], ["Gentle touch", ["ALM", "AVM", "PLM"]], ["Dopamine", ["CEP", "ADE", "PDE"]], ["Serotonin", ["NSM", "ADF", "HSN"]]]) {
  const b = document.createElement("button"), list = byClass(cs);
  b.textContent = "Silence " + label[0].toLowerCase() + label.slice(1);
  b.setAttribute("aria-pressed", false);
  b.onclick = () => { const off = b.getAttribute("aria-pressed") !== "true"; b.setAttribute("aria-pressed", off); silence(list, off); };
  $("presets").append(b);
}

const reverseCells = ["AVA", "AVD", "AVE"];
let driven = 0;
function drive(way) {
  driven = driven === way ? 0 : way;
  for (const i of byClass(["AVB"])) W.stage_drive(stage, i, 6 * driven);
  for (const i of byClass(reverseCells)) W.stage_drive(stage, i, -6 * driven);
  $("forward").setAttribute("aria-pressed", driven === 1);
  $("backward").setAttribute("aria-pressed", driven === -1);
}
$("forward").onclick = () => drive(1);
$("backward").onclick = () => drive(-1);

// Bars
const bars = (id, names) => names.map((n) => { const d = document.createElement("div"), i = document.createElement("i"); d.append(n, i); $(id).append(d); return i; });
const senseBars = bars("senses", SENSES.slice(0, 16)), chemBars = bars("chem", info.chemicals.map((c) => (/\d/.test(c) ? c.toUpperCase() : c[0].toUpperCase() + c.slice(1))));
$("hunger").oninput = () => W.stage_hunger(stage, +$("hunger").value);

// Body wave
const wave = $("wave"), wc = wave.getContext("2d"), COLS = 400, col = 20 / COLS;
wave.width = COLS; wave.height = LINKS - 1;
const css = (v) => { wave.style.color = `var(${v})`; const c = document.createElement("canvas").getContext("2d", { willReadFrequently: true }); c.fillStyle = getComputedStyle(wave).color; c.fillRect(0, 0, 1, 1); return [...c.getImageData(0, 0, 1, 1).data]; };
let poles;
const repaint = () => (poles = ["--cold", "--mid", "--hot"].map(css));
repaint(); matchMedia("(prefers-color-scheme: dark)").addEventListener("change", repaint);
let waveAt = 0;
function waveColumn(bend) {
  wc.drawImage(wave, -1, 0);
  const im = wc.createImageData(1, LINKS - 1);
  bend.forEach((c, i) => {
    const v = Math.max(-1, Math.min(1, c / 9)), p = v < 0 ? poles[0] : poles[2], a = Math.abs(v);
    im.data.set([0, 1, 2].map((k) => poles[1][k] + (p[k] - poles[1][k]) * a).concat(255), 4 * i);
  });
  wc.putImageData(im, COLS - 1, 0);
}

// Lab
function showLab(L) {
  const pc = (v) => (v > 0 ? "+" : "") + Math.round(100 * v) + "%", rows = [];
  const add = (what, sim, real, test) => rows.push(`<tr><td>${what}</td><td>${sim}</td><td>${real}</td><td>${test ? "<b>test</b>" : "trained"}</td></tr>`);
  add("Strides per second, on agar", L.normal.hz.toFixed(2), "0.26 to 0.36");
  add("Forward speed, mm/s", L.normal.forward.toFixed(2), "0.17 to 0.24");
  add("Time spent backing up", Math.round(100 * L.normal.reverse_share) + "%", "16%");
  add("Backing speed, mm/s", Math.abs(L.normal.reverse).toFixed(2), "0.24 to 0.33", 1);
  add("Strides per second, swimming in water", L.water.hz.toFixed(2), "about 2", 1);
  add("Muscle fires ahead of the bend by", Math.round(L.normal.lead) + "°", "about 45°", 1);
  for (const a of L.ablations) add(`${a.class} destroyed: forward speed`, pc(a.simulated[1]), pc(a.real[1]), 1);
  for (const a of L.ablations) add(`${a.class} destroyed: backing speed`, L.normal.reverse_share > 0.01 ? pc(a.simulated[2]) : "doesn't back up yet", pc(a.real[2]), 1);
  for (const u of L.senses) add(u.skill + ", score out of 1", `${u.with.toFixed(2)}, or ${u.without.toFixed(2)} with that sense cut`, "clearly better with it");
  const s = L.slowing.map((x) => [x.full, x.starved].map((v) => pc(v - 1)));
  add("Speed change on food, well fed", s[0][0], "slows");
  add("Speed change on food, starved", s[0][1], "slows much more");
  add("Same, well fed, dopamine cells destroyed", s[1][0], "stops slowing", 1);
  add("Same, starved, serotonin cells destroyed", s[2][1], "loses the extra slowing", 1);
  $("lab").innerHTML = `<tr><th>Measurement</th><th>Simulated</th><th>Real worm</th><th></th></tr>${rows.join("")}`;
}

if (!local) showLab(info.lab);

// Run
function showStages() {
  const last = info.generations.length - 1;
  $("gen").max = last; $("gen").value = last;
  think(last);
}
$("gen").oninput = () => think(+$("gen").value);
showStages();
W.stage_hunger(stage, 0.5);
new ResizeObserver(size).observe(dish);
size();
let smooth = 0, was = 0, owed = 0, tick = 0;
function advance(steps) {
  let o;
  while (steps > 0) {
    const n = Math.min(5, steps);
    W.stage_step(stage, n); steps -= n; waveAt += n * DT;
    o = look();
    smooth += (n * DT / 0.5) * (o.base[1] - smooth);
    if (waveAt >= col) { waveAt -= col; waveColumn(o.bend); trail.push([o.body[50], o.body[51]]); if (trail.length > 1200) trail.shift(); }
  }
  return o;
}
advance(2000);
place(0, look().body[0] + 1.9, look().body[1] + 0.9);
{ const o = look(); cam = [o.body[24], o.body[25]]; }
function frame(t) {
  const d = Math.min((t - was) / 1000, 0.1); was = t;
  if (!paused) { owed += d * speed; const n = Math.floor(owed / DT); owed -= n * DT; if (n) advance(n); }
  const o = look(), k = Math.min(1, d * 1.5 * Math.sqrt(speed));
  cam[0] += (o.body[24] - cam[0]) * k; cam[1] += (o.body[25] - cam[1]) * k;
  drawDish(o);
  if (tick++ % 4 === 0) {
    for (let i = 0; i < N; i++) { const a = dead.has(i) ? 0 : o.fire[i]; cells[i].style.setProperty("--a", a.toFixed(2)); cells[i].classList.toggle("lit", a > 0.5); }
    senseBars.forEach((b, i) => (b.style.transform = `scaleX(${Math.max(0.004, Math.min(1, Math.abs(o.sense[i]))).toFixed(3)})`));
    chemBars.forEach((b, i) => (b.style.transform = `scaleX(${Math.max(0.004, Math.min(1, o.chem[i])).toFixed(3)})`));
    if (document.activeElement !== $("hunger")) $("hunger").value = o.base[2];
    $("hungerv").textContent = Math.round(100 * o.base[2]) + "%";
  }
  requestAnimationFrame(frame);
}
drawDish(look());
if (matchMedia("(prefers-reduced-motion: reduce)").matches) $("pause").click();
requestAnimationFrame(frame);

// Brains still in training, only on the machine that trains them
if (local) {
  $("live").hidden = false;
  const ago = (t) => { const s = Math.max(0, Date.now() / 1000 - t); return s < 90 ? `${Math.round(s)} s ago` : s < 5400 ? `${Math.round(s / 60)} min ago` : `${Math.round(s / 3600)} h ago`; };
  let shown = live.brains[0], measured;
  const same = (a, b) => a.name === b.name && a.time === b.time;
  const measure = async () => {
    const b = shown;
    measured = b;
    $("lab").innerHTML = `<tr><td>Measuring ${b.name}...</td></tr>`;
    const L = await get("live/lab/" + b.name).then((r) => r.json());
    if (same(b, shown)) showLab(L);
  };
  const show = async (b) => { shown = b; Object.assign(info, await fetchBrain(b.name)); showStages(); draw(); };
  const draw = () => {
    const pick = $("brain");
    pick.replaceChildren(...live.brains.map((b) => new Option(`${b.name.replace(".json", "")}, ${ago(b.time)}`, b.name)));
    pick.value = shown.name;
    $("shown").textContent = `Generation ${info.generations.at(-1)}, saved ${ago(shown.time)}`;
    $("log").textContent = live.log ? `${live.log.name}, ${ago(live.log.time)}\n${live.log.lines.join("\n")}` : "";
  };
  $("brain").onchange = () => { $("follow").checked = false; show(live.brains.find((b) => b.name === $("brain").value)); };
  $("follow").onchange = () => $("follow").checked && show(live.brains[0]);
  $("measure").onclick = measure;
  draw(); measure();
  setInterval(async () => {
    live = await get("live/list").then((r) => r.json());
    const want = $("follow").checked ? live.brains[0] : live.brains.find((b) => b.name === shown.name);
    if (want && !same(want, shown)) await show(want);
    else if (document.activeElement !== $("brain")) draw();
  }, 5000);
}
