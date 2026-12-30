const LINKS = 25, NEAR = 2.5, WHOLE = 54, RIM = 26.2;

export function dishView(canvas, girth) {
  const g = canvas.getContext("2d"), grain = document.createElement("canvas");
  grain.width = grain.height = 256;
  const c = grain.getContext("2d"), im = c.createImageData(256, 256);
  for (let i = 0; i < im.data.length; i += 4) { const v = 90 + 160 * Math.random(); im.data.set([v, v, v, 20], i); }
  c.putImageData(im, 0, 0);

  let w = 1, zoom = 1, field = 5, want = 5, cam = null, trail = [], ring = null;
  const X = (x) => (x - cam[0]) * zoom + w / 2, Y = (y) => w / 2 - (y - cam[1]) * zoom;
  new ResizeObserver(() => {
    const r = devicePixelRatio || 1;
    w = canvas.clientWidth; canvas.width = canvas.height = w * r;
    g.setTransform(r, 0, 0, r, 0, 0);
  }).observe(canvas);

  function outline(pts) {
    const a = [], b = [];
    pts.forEach((p, i) => {
      const q = pts[Math.min(i + 1, LINKS)], o = pts[Math.max(i - 1, 0)], t = Math.atan2(o[1] - q[1], o[0] - q[0]), r = Math.max(0.042 * zoom, 1.4) * girth(i / LINKS);
      a.push([p[0] - r * Math.sin(t), p[1] + r * Math.cos(t)]);
      b.unshift([p[0] + r * Math.sin(t), p[1] - r * Math.cos(t)]);
    });
    const all = [...a, ...b], mid = (p, q) => [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2];
    g.beginPath(); g.moveTo(...mid(all[0], all.at(-1)));
    all.forEach((p, i) => g.quadraticCurveTo(...p, ...mid(p, all[(i + 1) % all.length])));
    g.closePath();
  }
  // Alpha follows the real spread of a drop that has soaked in.
  function soaked(m, color) {
    const at = [0, 0.15, 0.3, 0.45, 0.6, 0.8, 1], top = 170 * Math.min(1, m.peak / m.full);
    blob(m.x, m.y, 3 * m.sigma, at.map((q) => [q, color + Math.round(top * Math.exp(-4.5 * q * q) * (1 - q ** 4)).toString(16).padStart(2, "0")]));
  }
  function blob(x, y, r, stops) {
    const q = g.createRadialGradient(X(x), Y(y), 0, X(x), Y(y), r * zoom);
    stops.forEach(([at, color]) => q.addColorStop(at, color));
    g.fillStyle = q; g.beginPath(); g.arc(X(x), Y(y), r * zoom, 0, 7); g.fill();
  }

  return {
    walked: (x, y) => { trail.push([x, y]); if (trail.length > 6000) trail.shift(); },
    where: (e) => { const r = canvas.getBoundingClientRect(); return [(e.clientX - r.left - w / 2) / zoom + cam[0], (w / 2 - e.clientY + r.top) / zoom + cam[1]]; },
    zoomed: (by) => (want = Math.min(WHOLE, Math.max(NEAR, by ? want * by : 5))),
    field: () => field,
    touched: (x, y) => (ring = { x, y, t: 0 }),
    draw({ body, marks, goal, dt, speed }) {
      const mid = [body[24], body[25]];
      if (!cam) cam = [...mid];
      field += (want - field) * Math.min(1, dt * 10);
      zoom = w / field;
      const off = [mid[0] - cam[0], mid[1] - cam[1]], far = Math.hypot(...off), slack = field * 0.17;
      if (far > slack) for (const k of [0, 1]) cam[k] += off[k] * (1 - slack / far) * Math.min(1, dt * 3 * Math.sqrt(speed));
      // Zoomed out, the plate stays in the middle instead of the worm.
      const out = Math.hypot(...cam), room = Math.max(0, WHOLE / 2 - field / 2);
      if (out > room) for (const k of [0, 1]) cam[k] *= room / out;
      g.fillStyle = "#d5d6cc"; g.fillRect(0, 0, w, w);
      g.save();
      const s = zoom / 90, step = 256 * s, wrap = (v) => ((v % step) + step) % step;
      g.translate(wrap(-cam[0] * zoom) - step, wrap(cam[1] * zoom) - step); g.scale(s, s);
      g.fillStyle = g.createPattern(grain, "repeat"); g.fillRect(0, 0, w / s + 512, w / s + 512);
      g.restore();
      for (const m of marks) {
        if (m.kind === 1) soaked(m, "#3d8be0");
        if (m.kind === 2) soaked(m, "#cc3f7c");
        if (m.kind === 0) blob(m.x, m.y, 1.2, [[0, "#c2ab52a0"], [0.9, "#c2ab5290"], [0.97, "#a8923cb0"], [1, "#a8923c00"]]);
      }
      g.strokeStyle = "#5c5e55"; g.lineWidth = 0.4 * zoom;
      g.beginPath(); g.arc(X(0), Y(0), RIM * zoom, 0, 7); g.stroke();
      if (trail.length > 1) {
        g.strokeStyle = "#a9ab9f"; g.lineWidth = Math.max(1, 0.03 * zoom); g.lineJoin = "round";
        g.beginPath(); trail.forEach((p, i) => (i ? g.lineTo(X(p[0]), Y(p[1])) : g.moveTo(X(p[0]), Y(p[1])))); g.stroke();
      }
      const pts = [];
      for (let i = 0; i <= LINKS; i++) pts.push([X(body[2 * i]), Y(body[2 * i + 1])]);
      g.save(); g.translate(1.5, 3); outline(pts); g.fillStyle = "#3d403644"; g.fill(); g.restore();
      outline(pts); g.fillStyle = "#f3efdf"; g.fill(); g.strokeStyle = "#4d4a3c"; g.lineWidth = Math.min(1.2, 0.6 + zoom / 100); g.stroke();
      const line = (a, b, wide, color) => { g.strokeStyle = color; g.lineWidth = wide * zoom; g.lineCap = "round"; g.beginPath(); pts.slice(a, b).forEach((p, i) => (i ? g.lineTo(...p) : g.moveTo(...p))); g.stroke(); };
      line(4, 24, 0.032, "#857b5899"); line(0, 4, 0.014, "#6f6a5599");
      if (ring) {
        ring.t += dt;
        g.strokeStyle = "#1a1b17"; g.globalAlpha = Math.max(0, 1 - ring.t / 0.7); g.lineWidth = 2;
        g.beginPath(); g.arc(X(ring.x), Y(ring.y), 6 + 40 * ring.t, 0, 7); g.stroke(); g.globalAlpha = 1;
        if (ring.t > 0.7) ring = null;
      }
      if (goal && Math.hypot(goal.x - cam[0], goal.y - cam[1]) > field / 2 + (goal.kind === 0 ? 1 : 0)) {
        const t = Math.atan2(Y(goal.y) - w / 2, X(goal.x) - w / 2);
        g.save(); g.translate(w / 2, w / 2); g.rotate(t); g.translate(w / 2 - 22, 0);
        g.fillStyle = ["#8d7826", "#2265ad", "#a52b5e"][goal.kind];
        g.beginPath(); g.moveTo(12, 0); g.lineTo(-7, -9); g.lineTo(-7, 9); g.fill(); g.restore();
      }
      const v = g.createRadialGradient(w / 2, w / 2, w * 0.36, w / 2, w / 2, w / 2);
      v.addColorStop(0, "#0000"); v.addColorStop(0.93, "#0003"); v.addColorStop(1, "#000c");
      g.fillStyle = v; g.fillRect(0, 0, w, w);
    },
  };
}
