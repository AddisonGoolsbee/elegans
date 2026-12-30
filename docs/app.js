const version = new URL(import.meta.url).search;
const $ = (id) => document.getElementById(id);
const get = (u) => fetch(u + (u.startsWith("live/") ? "" : version)).then((r) => (r.ok ? r : Promise.reject(new Error(`${u}: ${r.status}`))));
const json = (u) => get(u).then((r) => r.json());
const local = location.hostname === "localhost";
window.onerror = (m) => { $("now").textContent = `This page broke: ${m}`; };
window.onunhandledrejection = (e) => window.onerror(e.reason?.message ?? e.reason);

async function fetchBrain(name) {
  const b = await get("live/brain/" + name).then((r) => r.arrayBuffer()), n = new Uint32Array(b, 0, 1)[0];
  return { generations: [...new Uint32Array(b, 4, n)], genes: b.slice(4 + 4 * n) };
}
let live = local && (await json("live/list"));
const [T, { brainView }, { dishView }, { meters }, wasm, brain, shape, info] = await Promise.all([
  import("./lib/three.js" + version), import("./brain.js" + version), import("./dish.js" + version), import("./meters.js" + version),
  WebAssembly.instantiateStreaming(get("worm.wasm")), json("data/brain.json"), json("data/shape.json"),
  local
    ? fetchBrain(live.brains[0].name).then((b) => ({ ...b, chemicals: live.chemicals }))
    : Promise.all([json("data/worm.json"), get("data/worm.bin").then((r) => r.arrayBuffer())]).then(([i, genes]) => ({ ...i, genes })),
]);

const W = wasm.instance.exports, seed = (Math.random() * 2 ** 31) | 0, stage = W.stage_new(seed);
const awake = (k) => W.sense_awake(k) === 1;
const neurons = brain.neurons.map((n) => ({ ...n, name: n.name.replace(/\/\d/, "") }));
const N = neurons.length, M = brain.muscles.length, LINKS = 25, SENSES = 19, DT = 0.01;
const parts = [["base", 4], ["body", 2 * (LINKS + 1)], ["bend", LINKS - 1], ["fire", N], ["muscle", M], ["sense", SENSES], ["chem", info.chemicals.length], ["organ", 3]];
function look() {
  const o = {};
  let i = W.stage_look(stage) / 4;
  const all = new Float32Array(W.memory.buffer);
  for (const [k, n] of parts) { o[k] = all.subarray(i, i + n); i += n; }
  return o;
}
const around = () => new Float32Array(W.memory.buffer, W.stage_around(stage), 52);
const FULL = [0, 60, 1];
// Drops as they are now, soaked in and paler.
function soaked() {
  const a = around(), v = [];
  for (let i = 0; i < 12; i++) { const [x, y, peak, sigma] = a.subarray(4 + 4 * i, 8 + 4 * i), kind = i < 6 ? 1 : 2; if (peak > 0) v.push({ kind, x, y, peak, sigma, full: FULL[kind] }); }
  return v;
}
function think() {
  tell(null);
  const n = W.stage_gene_count(stage), at = (info.generations.length - 1) * n * 4;
  if (info.genes.byteLength !== at + n * 4) throw new Error("the brain and the simulator are different versions");
  new Float32Array(W.memory.buffer, W.stage_genes(stage), n).set(new Float32Array(info.genes, at, n));
  W.stage_think(stage);
}

// What each neuron does
const throat = /^(I\d|M\d|MC|MI|NSM)/;
const sensing = /^(ASE|ASG|ASH|ASI|ASJ|ASK|ADF|ADL|AFD|AWA|AWB|AWC|AQR|PQR|URX|BAG|ALM|AVM|PLM|PVM|PVD|FLP|OLQ|OLL|IL1|IL2|CEP|ADE|PDE|PHA|PHB|PHC|URY|ALN|PLN)/;
const drives = /^(DA|DB|DD|VA|VB|VC|VD|AS|SMD|SMB|RMD|RME|RMF|RMH|SAB|SIA|SIB|SAA|URA|RIV|PDA|PDB|HSN|DVB)$/;
const kindOf = neurons.map((n) => (throat.test(n.name) ? 3 : sensing.test(n.class) ? 0 : drives.test(n.class) ? 2 : 1));
const JOBS = [
  [/^ASEL$/, "Tastes salt getting stronger."], [/^ASER$/, "Tastes salt getting weaker."], [/^AWA$/, "Smells food getting stronger."], [/^AWC$/, "Smells food fading."],
  [/^(ASI|ASJ|ASK|ASG|ADF)$/, "Smells whether food is around."], [/^ASH$/, "Feels harmful chemicals and bumps to the nose."], [/^(ADL|AWB)$/, "Smells things to avoid."], [/^PH[AB]$/, "Tastes harmful chemicals at the tail."],
  [/^AFD$/, "Feels warmth."], [/^(URX|AQR|PQR)$/, "Senses oxygen."], [/^BAG$/, "Senses oxygen dropping."], [/^(FLP|OLQ|IL1)$/, "Feels the nose touch something."],
  [/^(ALM|AVM)$/, "Feels a touch on the front half."], [/^PLM$/, "Feels a touch on the back half."], [/^(CEP|ADE|PDE)$/, "Feels bacteria underfoot. Releases dopamine."], [/^PVD$/, "Feels the body stretch."],
  [/^AV[ADE]$/, "In real worms, makes it back up."], [/^AVB$/, "In real worms, drives crawling forward."], [/^PVC$/, "In real worms, helps start crawling forward."], [/^DVA$/, "Feels the body stretch."],
  [/^RIC$/, "Signals hunger."], [/^NSM$/, "Senses food being swallowed. Releases serotonin."], [/^CAN$/, "Has no synapses at all, but real worms die without it."], [/^HSN$/, "Tells the vulva to lay eggs."], [/^MC$/, "Paces the throat's pumping."], [/^DVB$/, "Tells the gut to empty."],
];
const pulls = neurons.map(() => ({ D: 0, V: 0 }));
for (const [a, m, n] of brain.neuromuscular) pulls[a][brain.muscles[m][0]] += n;
function job(i) {
  const n = neurons[i], known = JOBS.find((j) => j[0].test(n.class));
  if (known) return known[1];
  const { D, V } = pulls[i], where = D > 3 * V ? "back" : V > 3 * D ? "belly" : "back and belly";
  if (kindOf[i] === 2 && D + V) return `${n.transmitter === "GABA" ? "Relaxes" : "Tightens"} muscles on the ${where} side.`;
  return ["A sensory neuron.", "Passes signals between other neurons.", "A motor neuron.", "Helps run the throat."][kindOf[i]];
}

const inputs = neurons.map(() => new Map()), outputs = neurons.map(() => new Map());
const join = (map, k, n) => map.set(k, (map.get(k) ?? 0) + n);
for (const [a, b, n] of brain.chemical) { join(outputs[a], b, n); join(inputs[b], a, n); }
for (const [a, b, n] of brain.gap) { join(outputs[a], b, n); join(outputs[b], a, n); join(inputs[a], b, n); join(inputs[b], a, n); }

// Left and right twins act together.
const index = new Map(neurons.map((n, i) => [n.name, i]));
function twins(i) {
  const m = neurons[i].name.match(/^(.+)([LR])$/), other = m && index.get(m[1] + (m[2] === "L" ? "R" : "L"));
  return other === undefined || other === null || neurons[other].class !== neurons[i].class ? { name: neurons[i].name, list: [i] } : { name: m[1], list: [i, other] };
}

// Dish and brain
const dish = dishView($("dish")), view = brainView(T, $("brain"), $("labels"), neurons, kindOf, shape, [...brain.chemical, ...brain.gap]);
const marks = [], dead = new Set(), firing = new Set();
let picked = new Set(), hover = -1, speed = 1, paused = false, pace = 0, told = null, clock = 0;
const WATCH = 4;
const felt = new Float32Array(SENSES);

function drop(kind, x, y) {
  W.stage_place(stage, kind, x, y);
  marks.push({ kind, x, y });
  const same = marks.filter((m) => m.kind === kind);
  if (same.length > 6) marks.splice(marks.indexOf(same[0]), 1);
}
// A twin that nobody touched shows what the touch really changed.
function tell(what) {
  if (told?.twin) W.stage_free(told.twin);
  told = what && { what, twin: W.stage_copy(stage), at: clock, went: 0, would: 0 };
}
function touch(part, at) {
  const { body } = look(), k = part ? 38 : 8;
  dish.touched(...(at ?? [body[k], body[k + 1]]));
  tell(part ? "You poked its tail." : "You poked its head.");
  W.stage_poke(stage, part);
}
function reach(x, y) {
  const { body } = look();
  let best = 0.12, part = -1;
  for (let i = 0; i <= LINKS; i++) { const d = Math.hypot(body[2 * i] - x, body[2 * i + 1] - y); if (d < best) { best = d; part = i < LINKS / 2 ? 0 : 1; } }
  return part;
}
$("dish").onclick = (e) => {
  const p = dish.where(e), part = pokes ? reach(...p) : -1;
  part < 0 ? drop(+document.querySelector("[name=tool]:checked").value, ...p) : touch(part, p);
};
$("dish").onpointermove = (e) => $("dish").classList.toggle("near", pokes && reach(...dish.where(e)) >= 0);
// Only what this worm can sense
for (const [k, kind] of [[2, 0], [0, 1], [5, 2]]) if (!awake(k)) document.querySelector(`[name=tool][value="${kind}"]`).parentElement.remove();
document.querySelector("[name=tool]").checked = true;
const pokes = awake(11);
if (!pokes) { $("head").remove(); $("tail").remove(); $("hint").textContent = "Click to drop."; }
$("clear").onclick = () => { W.stage_clear(stage); marks.length = 0; };
if (pokes) { $("head").onclick = () => touch(0); $("tail").onclick = () => touch(1); }
const pause = (on) => { paused = on; $("pause").setAttribute("aria-pressed", on); $("pause").textContent = on ? "Play" : "Pause"; };
$("pause").onclick = () => pause(!paused);
$("speed").onclick = () => { speed = { 1: 5, 5: 25, 25: 1 }[speed]; $("speed").textContent = speed + "x"; };
document.querySelectorAll("[name=view]").forEach((e) => (e.onchange = () => view.show(e.value)));

function choose(i) {
  $("card").hidden = i < 0;
  picked = new Set(i < 0 ? [] : twins(i).list);
  if (i < 0) return;
  const { name, list } = twins(i);
  $("card").className = `k${kindOf[i]}`;
  $("name").textContent = name + (list.length > 1 ? ", left and right" : "");
  $("role").textContent = job(i);
  for (const [id, maps] of [["from", inputs], ["to", outputs]]) {
    const sum = new Map();
    for (const k of list) for (const [j, n] of maps[k]) if (!list.includes(j)) { const t = twins(j); sum.set(t.name, { j, n: (sum.get(t.name)?.n ?? 0) + n }); }
    const top = [...sum].sort((a, b) => b[1].n - a[1].n).slice(0, 5).map(([label, { j }]) => { const b = document.createElement("button"); b.textContent = label; b.onclick = () => choose(j); return b; });
    $(id).replaceChildren(...(top.length ? top : [id === "to" && (pulls[i].D + pulls[i].V) ? "Muscles only" : "Nobody"]));
  }
  $("fire").setAttribute("aria-pressed", firing.has(i));
  $("mute").setAttribute("aria-pressed", dead.has(i));
}
function change(set, act, words) {
  const list = [...picked], on = !set.has(list[0]);
  tell(on && `You ${words} ${twins(list[0]).name}.`);
  for (const i of list) { on ? set.add(i) : set.delete(i); act(i, on); }
  choose(list[0]);
}
$("fire").onclick = () => change(firing, (i, on) => W.stage_drive(stage, i, on ? 6 : 0), "fired");
$("mute").onclick = () => change(dead, (i, on) => W.stage_alive(stage, i, on ? 0 : 1), "silenced");
$("close").onclick = () => choose(-1);
let down = null;
const spot = (e) => { const r = $("brain").getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
$("brain").addEventListener("pointerdown", (e) => { down = spot(e); });
$("brain").addEventListener("pointerup", (e) => { const p = spot(e); if (down && Math.hypot(p[0] - down[0], p[1] - down[1]) < 5) choose(view.pick(...p, 26)); down = null; });
$("brain").addEventListener("pointermove", (e) => { hover = e.buttons || e.pointerType === "touch" ? -1 : view.pick(...spot(e), 18); $("brain").classList.toggle("over", hover >= 0); });
$("brain").addEventListener("pointerleave", () => (hover = -1));
addEventListener("keydown", (e) => { if (e.key === "Escape") choose(-1); });

// Zoom and full screen
$("dish").addEventListener("wheel", (e) => { e.preventDefault(); dish.zoomed(Math.exp(Math.max(-60, Math.min(60, e.deltaY)) * 0.006)); }, { passive: false });
$("in").onclick = () => dish.zoomed(1 / 1.6);
$("out").onclick = () => dish.zoomed(1.6);
if (!document.fullscreenEnabled) $("full").remove();
else $("full").onclick = () => (document.fullscreenElement ? document.exitFullscreen() : $("side").requestFullscreen());
document.onfullscreenchange = () => { const on = !!document.fullscreenElement; $("full").setAttribute("aria-label", on ? "Leave full screen" : "Full screen"); on ? $("side").append($("meters"), $("now")) : $("foot").prepend($("card"), $("meters"), $("now")); };
function ruler() {
  const f = dish.field(), mm = [0.1, 0.2, 0.5, 1, 2, 5, 10].find((v) => v / f >= 0.12) ?? 10, text = `${mm} mm`;
  $("scale").style.width = `${(100 * mm) / f}%`;
  if ($("scale").textContent !== text) $("scale").textContent = text;
}
const meter = meters($("meters"), awake, brain.muscles);

// Words
const NOTICE = [[0, "ASEL", "tastes more salt"], [1, "ASER", "tastes less salt"], [2, "AWAL", "smells more food"], [3, "AWCL", "smells less food"], [5, "ASHL", "smells repellent"], [10, "FLPL", "nose bumped something"], [11, "ALML", "feels a touch"], [12, "PLML", "feels a touch"], [13, "CEPDL", "feels food underfoot"]].filter(([k]) => awake(k)).map(([k, n, text]) => ({ k, i: index.get(n), text }));
const SAY = { 0: "The taste of salt is getting stronger.", 1: "The taste of salt is fading.", 2: "The smell of food is getting stronger.", 3: "The smell of food is fading.", 5: "It smells repellent." };
function words(o) {
  const v = Math.abs(pace), doing = pace < -0.04 ? `Backing up at ${v.toFixed(2)} mm/s.` : v < 0.04 ? "Barely moving." : `Crawling at ${v.toFixed(2)} mm/s.`;
  if (told) {
    if (told.twin) return told.what;
    if (clock - told.at < WATCH + Math.max(5, 3 * speed)) {
      const { went, would } = told, more = (went - would) / Math.abs(would);
      return `${told.what} ${went < -0.02 && would > 0 ? "That made it back up." : Math.abs(went - would) < 0.01 || Math.abs(more) < 0.05 ? "It didn't care." : `That ${more < 0 ? "slowed it" : "sped it up"} by ${Math.round(100 * Math.min(1, Math.abs(more)))}%.`}`;
    }
    told = null;
  }
  if (awake(13) && felt[13] > 0.3) return `${o.organ[0] > 0.2 ? "Eating." : "On food, not eating."} ${doing}`;
  const k = [0, 1, 2, 3, 5].filter(awake).reduce((a, b) => (felt[b] > felt[a] ? b : a));
  const gone = (k === 1 && !marks.some((m) => m.kind === 1)) || (k === 3 && !marks.some((m) => m.kind === 0));
  if (gone && felt[k] > 0.12) return `${doing} It notices the ${k === 1 ? "salt" : "food"} is gone.`;
  if (felt[k] > 0.12) return `${doing} ${SAY[k]}`;
  return `${doing} ${around()[0] > 8 ? "The salt here isn't changing." : `Nothing to ${awake(2) ? "smell or " : ""}taste here.`}`;
}

// Run
think();
W.stage_reset(stage, seed);
W.stage_hunger(stage, 0.5);
let was = 0, owed = 0, walked = 0, spoke = -1;
function advance(steps) {
  let o;
  while (steps > 0) {
    const n = Math.min(5, steps), t = n * DT;
    W.stage_step(stage, n); steps -= n; clock += t; walked += t;
    o = look();
    pace += (t / 0.8) * (o.base[1] - pace);
    for (let i = 0; i < SENSES; i++) felt[i] += (t / 1.5) * (Math.max(0, o.sense[i]) - felt[i]);
    if (told?.twin) {
      told.went += o.base[1] * t;
      W.stage_step(told.twin, n);
      told.would += new Float32Array(W.memory.buffer, W.stage_look(told.twin), 2)[1] * t;
      if (clock - told.at >= WATCH) { told.went /= WATCH; told.would /= WATCH; W.stage_free(told.twin); told.twin = 0; }
    }
    meter.step(t, o, around());
    if (walked > 0.05) { walked = 0; dish.walked(o.body[50], o.body[51]); }
  }
}
advance(2000);
{
  const { body } = look(), t = Math.atan2(body[1] - body[25], body[0] - body[24]) + 0.9;
  drop(awake(2) ? 0 : 1, body[0] + 2.2 * Math.cos(t), body[1] + 2.2 * Math.sin(t));
}
function frame(t) {
  const dt = Math.min((t - was) / 1000, 0.1);
  was = t;
  if (!paused) { owed += dt * speed; const n = Math.floor(owed / DT); owed -= n * DT; advance(n); }
  const o = look();
  dish.draw({ body: o.body, marks: [...marks.filter((m) => m.kind === 0), ...soaked()], goal: marks.at(-1), dt, speed, throat: o.organ[0] });
  meter.draw(o); ruler();
  const tags = NOTICE.filter((n) => felt[n.k] > 0.15 && !dead.has(n.i)).sort((a, b) => felt[b.k] - felt[a.k]).slice(0, 3).map((n) => ({ i: n.i, html: `${twins(n.i).name} <b>${n.text}</b>` }));
  for (const i of new Set([hover, ...picked])) if (i >= 0) { const k = tags.findIndex((g) => g.i === i); if (k >= 0) tags.splice(k, 1); tags.unshift({ i, html: i === hover ? `${neurons[i].name} <b>${job(i)}</b>` : neurons[i].name }); }
  view.draw({ body: o.body, fire: o.fire, muscle: o.muscle, throat: o.organ[0], dead, picked, tags, dt, time: t / 1000 });
  if (Math.abs(t - spoke) > 400) { spoke = t; const s = words(o); if ($("now").textContent !== s) $("now").textContent = s; }
  requestAnimationFrame(frame);
}
if (matchMedia("(prefers-reduced-motion: reduce)").matches) pause(true);
requestAnimationFrame(frame);

// How real is it
$("open").onclick = () => $("about").showModal();
$("about").onclick = (e) => { if (e.target === $("about")) $("about").close(); };
function showLab(L) {
  const rows = [], share = (v) => `${Math.round(100 * v)}%`, pc = (v) => (v > 0 ? "+" : "") + share(v);
  const add = (what, sim, real, ok) => rows.push(`<tr><td>${what}</td><td class="${ok ? "" : "off"}">${sim}</td><td>${real}</td></tr>`);
  const n = L.normal, skill = (name) => { const s = L.senses.find((s) => s.skill === name), ok = s.with > 0.3 && s.with > 3 * Math.max(0, s.without); return [ok ? "yes" : "no", "yes", ok]; };
  const inside = (v, a, b) => Math.round(v * 100) / 100 >= a && Math.round(v * 100) / 100 <= b;
  if (awake(2)) add("Finds food by smell", ...skill("Finding food"));
  add("Finds salt by taste", ...skill("Finding salt"));
  add("Crawling speed, mm/s", n.forward.toFixed(2), "0.16 to 0.31", inside(n.forward, 0.16, 0.31));
  add("Strides per second", n.hz.toFixed(2), "0.41 to 0.70", inside(n.hz, 0.41, 0.7));
  add("Strides per second in water", L.water.hz.toFixed(1), "about 2", L.water.hz > 1.5);
  add("Time spent backing up", share(n.reverse_share), "16%", inside(n.reverse_share, 0.1, 0.22));
  for (const a of L.ablations) add(`Speed after killing ${a.class}`, pc(a.simulated[1]), pc(a.real[1]), Math.abs(a.simulated[1] - a.real[1]) < 0.1);
  $("lab").innerHTML = `<tr><th></th><th>This worm</th><th>Real worm</th></tr>${rows.join("")}`;
}
if (!local) showLab(info.lab);

// Brains still in training, only on the machine that trains them
if (local) {
  $("live").hidden = false;
  const ago = (t) => { const s = Math.max(0, Date.now() / 1000 - t); return s < 90 ? `${Math.round(s)} s ago` : s < 5400 ? `${Math.round(s / 60)} min ago` : `${Math.round(s / 3600)} h ago`; };
  const same = (a, b) => a.name === b.name && a.time === b.time;
  let shown = live.brains[0];
  const measure = async () => {
    const b = shown;
    $("lab").innerHTML = `<tr><td>Measuring ${b.name}...</td></tr>`;
    const L = await json("live/lab/" + b.name);
    if (same(b, shown)) showLab(L);
  };
  const draw = () => {
    $("which").replaceChildren(...live.brains.map((b) => new Option(`${b.name.replace(".json", "")}, ${ago(b.time)}`, b.name)));
    $("which").value = shown.name;
    $("open").textContent = `${shown.name.replace(/^.*\/|\.json$/g, "")}, generation ${info.generations.at(-1)}, ${ago(shown.time)}`;
    $("log").textContent = live.log ? `${live.log.name}, ${ago(live.log.time)}\n${live.log.lines.join("\n")}` : "";
  };
  const show = async (b) => { shown = b; Object.assign(info, await fetchBrain(b.name)); think(); draw(); $("lab").innerHTML = "<tr><td>Not measured yet.</td></tr>"; };
  $("which").onchange = () => { $("follow").checked = false; show(live.brains.find((b) => b.name === $("which").value)); };
  $("follow").onchange = () => $("follow").checked && show(live.brains[0]);
  $("measure").onclick = measure;
  draw(); measure();
  setInterval(async () => {
    live = await json("live/list");
    const want = $("follow").checked ? live.brains[0] : live.brains.find((b) => b.name === shown.name);
    if (want && !same(want, shown)) await show(want);
    else if (document.activeElement !== $("which")) draw();
  }, 5000);
}
window.worm = { look, dish, stage: W, at: stage, choose, view, state: () => ({ pace, felt: [...felt], marks, clock }) };
