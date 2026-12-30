// Bars for what the worm senses and what it does.
export function meters(root, awake, muscles) {
  const rows = [], shown = {};
  const add = (group, label, kind, read, title = "") => {
    const el = document.createElement("div");
    el.className = `meter ${kind}`; el.title = title;
    el.innerHTML = `<span>${label}</span><i><b></b>${kind === "tick" ? "<u></u>" : ""}</i><em></em>`;
    group.append(el);
    rows.push({ kind, read, bar: el.querySelector("b"), tick: el.querySelector("u"), text: el.querySelector("em") });
  };
  const group = (name, cls) => { const d = document.createElement("section"); d.className = cls; d.innerHTML = `<h3>${name}</h3>`; root.append(d); return d; };
  const side = (v, dead, neg, pos) => (Math.abs(v) < dead ? "" : v < 0 ? neg : pos);
  const senses = group("What it senses", "k0"), moves = group("What it does", "k2");

  add(senses, "Salt at nose", "tick", () => [shown.salt / 70, `${shown.salt.toFixed(0)} mM`, shown.used / 70], "The line is the level it has got used to. It only notices salt above or below that.");
  add(senses, "Salt change", "both", () => [shown.change, side(shown.change, 0.05, "falling", "rising") || "steady"], "Rising drives the neuron ASEL, falling drives ASER.");
  add(senses, "Repellent at nose", "one", () => [shown.bad, shown.bad.toFixed(2)]);
  add(senses, "Repellent at tail", "one", () => [shown.badTail, shown.badTail.toFixed(2)]);
  if (awake(11)) add(senses, "Touch, front half", "one", () => [shown.front, shown.front > 0.05 ? "yes" : "no"]);
  if (awake(12)) add(senses, "Touch, back half", "one", () => [shown.back, shown.back > 0.05 ? "yes" : "no"]);
  const off = [[2, "smell"], [13, "food"], [7, "warmth"], [8, "oxygen"], [17, "hunger"]].filter(([k]) => !awake(k)).map((x) => x[1]);
  if (off.length) { const p = document.createElement("p"); p.textContent = `Not switched on yet: ${off.join(", ")}.`; senses.append(p); }

  add(moves, "Speed", "both", () => [shown.speed / 0.35, `${Math.abs(shown.speed).toFixed(2)} mm/s ${side(shown.speed, 0.02, "back", "ahead")}`]);
  add(moves, "Turning", "both", () => [-shown.turn / 60, `${Math.abs(shown.turn).toFixed(0)}°/s ${side(shown.turn, 2, "right", "left")}`]);
  const strips = ["Back", "Belly"].map((name, k) => {
    const el = document.createElement("div");
    el.className = "meter strip";
    el.innerHTML = `<span>${name} muscles</span><i>${"<s></s>".repeat(24)}</i><em>${k ? "" : "head to tail"}</em>`;
    moves.append(el);
    return [...el.querySelectorAll("s")];
  });
  const place = muscles.map((m) => [m[0] === "D" ? 0 : 1, +m.slice(2) - 1]);

  let heading = null;
  const ease = (k, v, t, tau) => (shown[k] = shown[k] === undefined ? v : shown[k] + Math.min(1, t / tau) * (v - shown[k]));
  return {
    step(t, o, a) {
      ease("salt", a[0], t, 0.1); ease("used", a[1], t, 0.1);
      ease("change", o.sense[0] - o.sense[1], t, 0.3);
      ease("bad", Math.min(1, a[2]), t, 0.1); ease("badTail", Math.min(1, a[3]), t, 0.1);
      ease("front", o.sense[11], t, 0.1); ease("back", o.sense[12], t, 0.1);
      ease("speed", o.base[1], t, 0.3);
      const h = Math.atan2(o.body[1] - o.body[51], o.body[0] - o.body[50]);
      if (heading !== null) ease("turn", (Math.atan2(Math.sin(h - heading), Math.cos(h - heading)) / t) * (180 / Math.PI), t, 1.8);
      heading = h;
    },
    draw(o) {
      if (shown.turn === undefined) return;
      for (const r of rows) {
        const [v, text, tick] = r.read(), x = Math.max(r.kind === "both" ? -1 : 0, Math.min(1, v));
        if (r.kind === "both") { r.bar.style.left = `${50 + 50 * Math.min(0, x)}%`; r.bar.style.width = `${50 * Math.abs(x)}%`; }
        else r.bar.style.width = `${100 * x}%`;
        if (r.tick) r.tick.style.left = `${100 * Math.min(1, tick)}%`;
        if (r.text.textContent !== text) r.text.textContent = text;
      }
      const sum = [new Float32Array(24), new Float32Array(24)];
      place.forEach(([k, i], m) => (sum[k][i] += o.muscle[m] / 2));
      strips.forEach((cells, k) => cells.forEach((c, i) => (c.style.opacity = 0.08 + 0.92 * Math.min(1, sum[k][i]))));
    },
  };
}
