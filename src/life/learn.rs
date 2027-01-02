//! Slopes of the score along every gene, by running a life backwards. For training only.
use super::*;
use crate::body::learn as body;
use crate::body::learn::Pose;
use crate::body::{LINK, joint_stiffness};
use crate::brain::learn::{Slopes, View, Want};
use crate::brain::{Anatomy, MUSCLES, NEURONS, SENSES, Sense};
use crate::dish::Blob;
use crate::lanes::{Noise, exp};
use crate::worm::HOME;

pub mod outside;

struct Shot {
    tired: [Lanes; NEURONS],
    tension: [Lanes; JOINTS],
    level: [Lanes; NEURONS],
    muscle: [Lanes; MUSCLES],
    organ: [Lanes; 3],
    chemical: [Lanes; 32],
    angle: [Lanes; LINKS],
    cos: [Lanes; LINKS],
    sin: [Lanes; LINKS],
    curvature: [Lanes; JOINTS],
    center: [Lanes; 2],
    speed: Lanes,
    head: [Lanes; 2],
    used_to: [Lanes; 3],
    oxygen_was: Lanes,
    hunger: Lanes,
    senses: [Lanes; SENSES],
    noise: Noise<LANES>,
}

impl Shot {
    fn of(w: &Worm<LANES>) -> Self {
        let tension = w.mind.pull().1;
        Self {
            tired: w.mind.tired(),
            tension,
            level: *w.mind.level.first_chunk().unwrap(),
            muscle: w.mind.muscle,
            organ: w.mind.organ,
            chemical: w.mind.chemical,
            angle: w.body.angle,
            cos: w.body.cos,
            sin: w.body.sin,
            curvature: w.body.curvature,
            center: w.body.center,
            speed: w.body.speed,
            head: w.body.head,
            used_to: w.used_to,
            oxygen_was: w.oxygen_was,
            hunger: w.hunger,
            senses: w.senses,
            noise: w.noise.clone(),
        }
    }

    fn pose(&self) -> Pose<'_, LANES> {
        Pose { angle: &self.angle, cos: &self.cos, sin: &self.sin, center: &self.center }
    }

    fn view(&self) -> View<'_, LANES> {
        View { tired: &self.tired, level: &self.level, muscle: &self.muscle, organ: &self.organ, chemical: &self.chemical }
    }
}

/// Weights of each term in the total, in the order of `Score::names`.
pub fn prices(seeking: f32) -> [f32; TERMS] {
    std::array::from_fn(|i| {
        let mut v = [0.0; TERMS];
        v[i] = 1.0;
        Score::from_values(v).total(seeking)
    })
}

/// The same with some parts at prices of their own, as in `turn=40,steer=4`.
pub fn priced(seeking: f32, own: &str) -> [f32; TERMS] {
    let mut out = prices(seeking);
    for part in own.split(',').filter(|p| !p.is_empty()) {
        let (name, price) = part.split_once('=').unwrap_or_else(|| panic!("{part} should look like turn=40"));
        let i = Score::names().iter().position(|n| *n == name).unwrap_or_else(|| panic!("no part called {name}"));
        out[i] = price.parse().unwrap();
    }
    out
}

/// What to teach.
pub struct Aim {
    pub price: [f32; TERMS],
    /// How much of a slope survives each step on its way back through the brain and the bends of
    /// the body. Position and heading are never faded, since nothing in them decays.
    pub keep: f32,
}

/// Slope of the priced score along each gene, for each worm, and how worn they end up.
pub fn study(a: &Anatomy, genes: &[f32], set: &Setup, seconds: f32, aim: &Aim) -> (Vec<Lanes>, Worn) {
    let b = &a.compile(genes);
    let steps = (seconds / DT) as usize;
    let mut shots = Vec::with_capacity(steps + 1);
    let (w, fallen) = tape(b, set, steps, |_, w| shots.push(Shot::of(w)));
    let far = shots.iter().flat_map(|s| (0..LANES).map(|l| s.center[0][l].hypot(s.center[1][l]))).fold(0.0, f32::max);
    assert!(far < set.dish.wall - 1.0, "slopes know nothing of the wall");
    let mut slopes = Slopes::new(b);
    rewind(b, &shots, &fallen, set, aim, &mut slopes);
    (a.gene_slopes(genes, b, &slopes), Worn::of(&w.mind))
}

/// Lives a life, showing `see` the worms after each number of steps from 0 on. Returns the worms at
/// the end and where drops fell.
fn tape(b: &Brain, set: &Setup, steps: usize, mut see: impl FnMut(usize, &Worm<LANES>)) -> (Worm<LANES>, Fallen) {
    let mut d = set.dish.clone();
    let mut w = set.hatch();
    let mut fallen = vec![];
    see(0, &w);
    for k in 0..steps {
        d.drip = set.drip(k);
        d.salt_base = set.salt(k);
        w.poke = set.touch(k);
        set.rain(k, &w.body.head, &w.body.center, &mut fallen);
        set.puddles(k, &fallen, &mut d);
        w.step(b, &d);
        see(k + 1, &w);
    }
    (w, fallen)
}

/// What the loss wants of the parts of a worm outside brain and body.
struct Rest {
    used_to: [Lanes; 3],
    oxygen_was: Lanes,
}

fn rewind(b: &Brain, shots: &[Shot], fallen: &Fallen, set: &Setup, aim: &Aim, slopes: &mut Slopes<LANES>) {
    let steps = shots.len() - 1;
    let span = scored(steps);
    let n = span.len() as f32;
    let z = [0.0f32; LANES];
    let mut d = set.dish.clone();
    let stiff = joint_stiffness();
    let [shape, straight, salt, steer, back, joints, turn, heed, quiet, clean, _, cells] = aim.price;
    let feelers = b.touch_cells();

    let mut asks = Asks::default();
    span.clone().step_by(WINDOW).for_each(|first| asks.next(set, &shots[first + 1].center));
    let fits: Vec<[(f32, Fit); LANES]> = span
        .clone()
        .step_by(WINDOW)
        .map(|first| {
            std::array::from_fn(|l| {
                let mut f = Fit::asked(&asks, (first - span.start) / WINDOW, l);
                (0..WINDOW).for_each(|k| f.add(k, &shots[first + k + 1].curvature, l));
                (f.best().0, f)
            })
        })
        .collect();
    let late = (LATE * steps as f32) as usize;
    let asked = asks.asked();
    let seen: Vec<[Fit; LANES]> = fits.iter().map(|w| w.map(|f| f.1)).collect();
    let missed = [Way::Ahead, Way::Back].map(|way| misses(&seen, &asks, way));
    // Weighing joints unequally makes the score depend on where in the stride each window is said to start.
    let on_start: Vec<Lanes> = (0..seen.len())
        .map(|i| {
            std::array::from_fn(|l| {
                asks.way[i][l].map_or(0.0, |w| {
                    let (start, fit) = &fits[i][l];
                    let slide = fit.slide(*start);
                    let pull: f32 = (0..JOINTS).map(|j| missed[w as usize][j] * slide[j]).sum();
                    4.0 * joints * pull / POWER / asked[w as usize] / fit.best().1
                })
            })
        })
        .collect();
    let on_kink = [Way::Ahead, Way::Back].map(|way| {
        let (kink, pairs) = kinks(&seen, &asks, way);
        let price = 2.0 * KINK * straight / JOINTS as f32 / pairs / WINDOW as f32;
        let windows: Lanes = std::array::from_fn(|l| asks.shared(l, way).len().max(1) as f32);
        kink.map(|k| -> Lanes { std::array::from_fn(|l| price * k[l] / windows[l]) })
    });
    let on_turn: Vec<Lanes> = span
        .clone()
        .step_by(STRETCH)
        .map(|first| {
            let from = std::array::from_fn(|l| facing(&shots[first + 1].angle, l));
            let turns = turns(&from, &shots[first + STRETCH].angle);
            std::array::from_fn(|l| {
                let slope = |x: f32| x / x.hypot(1.0);
                let both = if asks.plain(set, l, (first - span.start) / STRETCH) { 0.5 } else { 0.0 } * slope(0.5 * (turns[l] + turns[(l + PAIR) % LANES])) / PAIR as f32;
                let alone = if set.task(l) == Task::Bare { slope(turns[l]) / set.count(Task::Bare) } else { 0.0 };
                straight * PER_MINUTE * STRETCH as f32 / n * (both + alone)
            })
        })
        .collect();
    let on_window: Vec<Lanes> = span
        .clone()
        .step_by(WINDOW)
        .map(|first| {
            let i = (first - span.start) / WINDOW;
            let (was, now) = (&shots[first + 1], &shots[first + WINDOW]);
            let turned = std::array::from_fn(|l| facing(&now.angle, l) - facing(&was.angle, l));
            std::array::from_fn(|l| {
                let steering = (asks.way[i][l] == Some(Way::Ahead))
                    .then(|| wanted(&was.center, &was.angle, set, l))
                    .flatten()
                    .map_or(0.0, |want| steer * astray(turned[l] - want).1 * per_turn(n, set));
                let backing = asks.way[i][l] == Some(Way::Back);
                let sharp = if asks.sharp[i][l] {
                    turn * set.off_turn(l, turned[l]).1 / asks.turned()
                } else {
                    0.0
                };
                let c = curl(&turned, l);
                let per_radian = 0.5 * 60.0 / TAU / (WINDOW as f32 * DT);
                steering + sharp + if backing { SPIN * straight * c / c.hypot(1.0) * per_radian / (0.5 * asked[1]) } else { 0.0 }
            })
        })
        .collect();
    let mut fired = [[0.0f64; MOVES]; KNOWN.len()];
    let mut moved = [0.0f32; MOVES];
    for k in span.clone() {
        for l in 0..LANES {
            if let Some(m) = doing(set, shots[k + 1].speed[l], l) {
                moved[m] += 1.0;
                for (sum, class) in fired.iter_mut().zip(&b.known) {
                    sum[m] += class.iter().map(|&i| release(shots[k + 1].level[i][l]) as f64).sum::<f64>() / class.len() as f64;
                }
            }
        }
    }
    let share = shares(moved);
    let on_cells = cells_off(&fired, share).map(|c| c.1.map(|x| cells * x));
    let on_goal = salt / (steps - late) as f32 / set.count(Task::Salt);

    let mut mind = Want::<LANES>::default();
    let mut body = body::Want { angle: [z; LINKS], center: [z; 2] };
    let mut rest = Rest { used_to: [z; 3], oxygen_was: z };
    for k in (0..steps).rev() {
        let (was, now) = (&shots[k], &shots[k + 1]);
        d.salt_base = set.salt(k);
        set.puddles(k, fallen, &mut d);
        let mut bend = [z; JOINTS];
        if span.contains(&k) {
            let at = k - span.start;
            for l in 0..LANES {
                let (start, fit) = &fits[at / WINDOW][l];
                let (real_bend, phase) = fit.way.real();
                let price = |j: usize| {
                    if asks.heed[at / WINDOW][l] {
                        return 2.0 / POWER * heed / asks.heeded();
                    }
                    asks.way[at / WINDOW][l].map_or(0.0, |w| {
                        let whole = if w == Way::Ahead { shape } else { back };
                        2.0 / POWER * ((whole + 2.0 * joints * missed[w as usize][j]) / asked[w as usize])
                    })
                };
                for j in 0..JOINTS {
                    let (ahead, real) = (fit.angle(at) + start + phase[j]).sin_cos();
                    bend[j][l] = (price(j) * (real + fit.mean(j) - now.curvature[j][l] / real_bend[j])
                        - on_start[at / WINDOW][l] * ahead)
                        / real_bend[j];
                    if let Some(way) = asks.way[at / WINDOW][l].filter(|_| asks.way[at / WINDOW][l] == asks.way[at / WINDOW][(l + PAIR) % LANES]) {
                        bend[j][l] -= on_kink[way as usize][j][l] / real_bend[j];
                    }
                }
            }
        }
        if span.contains(&k) {
            let at = k - span.start;
            for (edge, sign) in [(0, 1.0), (STRETCH - 1, -1.0)] {
                if at % STRETCH == edge {
                    for i in 0..LINKS {
                        for l in 0..LANES {
                            body.angle[i][l] += sign * on_turn[at / STRETCH][l] / LINKS as f32;
                        }
                    }
                }
            }
        }
        if span.contains(&k) {
            let at = k - span.start;
            for (edge, sign) in [(0, 1.0), (WINDOW - 1, -1.0)] {
                if at % WINDOW == edge {
                    let i = at / WINDOW;
                    let (start, end) = (&shots[span.start + i * WINDOW + 1].center, &shots[span.start + (i + 1) * WINDOW].center);
                    for l in (0..LANES).filter(|&l| asks.sharp[i][l] && set.darts(l) && !set.bolts(l)) {
                        for a in 0..2 {
                            let pull = 2.0 * turn * STAY * (end[a][l] - start[a][l]) / (ROOM * ROOM) / asks.turned();
                            body.center[a][l] += sign * pull;
                        }
                    }
                    for i in 0..LINKS {
                        for l in 0..LANES {
                            body.angle[i][l] += sign * on_window[at / WINDOW][l] / LINKS as f32;
                        }
                    }
                }
            }
        }
        if span.contains(&k) && [0, DART - 1].contains(&((k - span.start) % WINDOW)) {
            let (i, at) = ((k - span.start) / WINDOW, (k - span.start) % WINDOW);
            let (start, end) = (&shots[span.start + i * WINDOW + 1], &shots[span.start + i * WINDOW + DART]);
            for l in (0..LANES).filter(|&l| asks.sharp[i][l] && set.darts(l)) {
                let (_, by_end, by_facing) = undarted(start.center.map(|a| a[l]), end.center.map(|a| a[l]), facing(&start.angle, l));
                let price = turn / asks.turned();
                for a in 0..2 {
                    body.center[a][l] -= if at == 0 { -price } else { price } * by_end[a];
                }
                if at == 0 {
                    (0..LINKS).for_each(|i| body.angle[i][l] -= price * by_facing / LINKS as f32);
                }
            }
        }
        if k >= late {
            for l in set.lanes(Task::Salt) {
                let (dx, dy) = (d.salt[0].x[l] - now.center[0][l], d.salt[0].y[l] - now.center[1][l]);
                let r = dx.hypot(dy).max(1e-3);
                if r < 4.0 * set.start[l] {
                    body.center[0][l] += on_goal / set.start[l] * dx / r;
                    body.center[1][l] += on_goal / set.start[l] * dy / r;
                }
            }
        }
        if span.contains(&k) {
            let price = clean / n / set.littered().count().max(1) as f32;
            let mut head = [z; 2];
            for l in set.littered() {
                let (_, by) = bitter(&d, now.head[0][l], now.head[1][l], l);
                (0..2).for_each(|a| head[a][l] = -price * by[a]);
            }
            hang(now, &head, &[z; 2], &mut body);
        }
        unbend(&bend, &mut body.angle);
        let (pull, tension) = body::back(&was.pose(), &now.pose(), &now.tension, &d.drag, &stiff, DT, &mut body, &z);
        mind.pull(&pull, &tension);
        if span.contains(&k) {
            for &i in &feelers {
                for l in set.untouched() {
                    mind.level[i][l] -= quiet * unrest(now.level[i][l]).1 / set.calls(&feelers, n);
                }
            }
        }
        if span.contains(&k) {
            for l in 0..LANES {
                let Some(m) = doing(set, now.speed[l], l) else { continue };
                for (on, class) in on_cells.iter().zip(&b.known) {
                    for &i in class {
                        mind.level[i][l] += on[m.min(1)] * share[m] * 0.5 / (1.0 + now.level[i][l].abs()).powi(2) / class.len() as f32;
                    }
                }
            }
        }
        let (senses, felt) = mind.back(
            b, &was.view(), &now.view(), &now.senses, &was.curvature, &mut was.noise.clone(), k as u32, slopes,
        );
        unbend(&felt, &mut body.angle);
        sense_back(b, was, &d, &senses, &mut rest, &mut body, &mut mind, slopes);
        fade(aim.keep, &mut mind, &mut body);
    }
}

fn unbend(bend: &[Lanes; JOINTS], angle: &mut [Lanes; LINKS]) {
    for j in 0..JOINTS {
        for l in 0..LANES {
            angle[j][l] += bend[j][l] / LINK;
            angle[j + 1][l] -= bend[j][l] / LINK;
        }
    }
}

/// Shape and brain fade. Heading does not.
fn fade(keep: f32, mind: &mut Want<LANES>, body: &mut body::Want<LANES>) {
    mind.level.iter_mut().flatten().for_each(|x| *x *= keep);
    mind.muscle.iter_mut().flatten().for_each(|x| *x *= keep);
    for l in 0..LANES {
        let whole = body.angle.iter().map(|a| a[l]).sum::<f32>() / LINKS as f32;
        for a in &mut body.angle {
            a[l] = whole + keep * (a[l] - whole);
        }
    }
}

/// Repellent at a spot, and its slope.
fn bitter(d: &Dish<LANES, DROPS>, x: f32, y: f32, l: usize) -> (f32, [f32; 2]) {
    d.repellent.iter().fold((0.0, [0.0; 2]), |(sum, by), r| {
        let (dx, dy) = (x - r.x[l], y - r.y[l]);
        let level = r.peak[l] * (-(dx * dx + dy * dy) * r.tight[l]).exp();
        let g = -2.0 * r.tight[l] * level;
        (sum + level, [by[0] + g * dx, by[1] + g * dy])
    })
}

/// Passes on what the head and the tail want. The head hangs off the center, and the tail off the head.
fn hang(at: &Shot, head: &[Lanes; 2], tail: &[Lanes; 2], body: &mut body::Want<LANES>) {
    for i in 0..LINKS {
        let arm = LINK / LINKS as f32 * ((LINKS - i) as f32 - 0.5);
        for l in 0..LANES {
            let (nx, ny) = (-at.sin[i][l], at.cos[i][l]);
            let (gx, gy) = (head[0][l] + tail[0][l], head[1][l] + tail[1][l]);
            body.angle[i][l] += arm * (gx * nx + gy * ny) - LINK * (tail[0][l] * nx + tail[1][l] * ny);
        }
    }
    for a in 0..2 {
        for l in 0..LANES {
            body.center[a][l] += head[a][l] + tail[a][l];
        }
    }
}

/// `Worm::sense` run backwards. Hunger is taken as given.
fn sense_back(
    b: &Brain, was: &Shot, d: &Dish<LANES, DROPS>, want: &[Lanes; SENSES], rest: &mut Rest, body: &mut body::Want<LANES>,
    mind: &mut Want<LANES>, slopes: &mut Slopes<LANES>,
) {
    let [x, y] = &was.head;
    let (mut tx, mut ty) = (*x, *y);
    for i in 0..LINKS {
        for l in 0..LANES {
            tx[l] -= LINK * was.cos[i][l];
            ty[l] -= LINK * was.sin[i][l];
        }
    }
    let now = [d.salt_at(x, y), d.odor_at(x, y), d.warmth_at(x, y)];
    let food = d.food_at(x, y);
    let oxygen = Dish::<LANES, DROPS>::oxygen(&food);
    let (mut head, mut tail) = ([[0.0f32; LANES]; 2], [[0.0f32; LANES]; 2]);
    let lawn = &d.lawn[0];
    for l in 0..LANES {
        let got = |s: Sense, raw: f32| if raw.abs() < 1.0 { want[s as usize][l] } else { 0.0 };
        let mut field = [0.0f32; 3];
        for (i, (up, down, floor, gain)) in
            [(Sense::SaltUp, Sense::SaltDown, 1.0, 10.0), (Sense::OdorUp, Sense::OdorDown, 0.01, 10.0)].into_iter().enumerate()
        {
            let base = was.used_to[i][l] + floor;
            let rise = gain * (now[i][l] - was.used_to[i][l]) / base;
            let g = gain * if rise > 0.0 { got(up, rise) } else { -got(down, rise) };
            field[i] += g / base;
            rest.used_to[i][l] = rest.used_to[i][l] * (1.0 - b.adapt[i]) + {
                let step = rest.used_to[i][l];
                field[i] += b.adapt[i] * step;
                slopes.adapt[i][l] += step * (now[i][l] - was.used_to[i][l]);
                -g * (now[i][l] + floor) / (base * base)
            };
        }
        field[1] += got(Sense::FoodSmell, now[1][l]);
        {
            let gap = now[2][l] - was.used_to[2][l];
            let raw = now[2][l] - HOME + 0.5;
            let gate = raw.clamp(0.0, 1.0);
            let g = 8.0 * got(Sense::Warming, gate * 8.0 * gap);
            let step = rest.used_to[2][l];
            field[2] += g * gate + if (0.0..1.0).contains(&raw) { g * gap } else { 0.0 } + b.adapt[2] * step;
            slopes.adapt[2][l] += step * gap;
            rest.used_to[2][l] = step * (1.0 - b.adapt[2]) - g * gate;
        }
        let mut air = got(Sense::Oxygen, (oxygen[l] - 13.0) / 8.0) / 8.0;
        let drop = (was.oxygen_was[l] - oxygen[l]) / 4.0;
        let g = if drop > 0.0 { got(Sense::OxygenDrop, drop) / 4.0 } else { 0.0 };
        air += DT / 2.0 * rest.oxygen_was[l] - g;
        rest.oxygen_was[l] = rest.oxygen_was[l] * (1.0 - DT / 2.0) + g;
        let eager = 0.4 + 0.6 * was.hunger[l];
        let bite = got(Sense::Swallow, food[l] * was.organ[0][l] * eager) * eager;
        mind.organ[0][l] += bite * food[l];
        let meal = bite * was.organ[0][l] - 8.0 * air;

        // The first drop of salt takes what the others leave, so a dish of one sums as it always did.
        let level = |b: &Blob<LANES>| b.peak[l] * exp(-((x[l] - b.x[l]).powi(2) + (y[l] - b.y[l]).powi(2)) * b.tight[l]);
        let others: f32 = d.salt[1..].iter().map(level).sum();
        for (i, b) in d.salt.iter().enumerate() {
            let own = if i == 0 { now[0][l] - d.salt_base[l] - others } else { level(b) };
            let g = -2.0 * b.tight[l] * field[0] * own;
            head[0][l] += g * (x[l] - b.x[l]);
            head[1][l] += g * (y[l] - b.y[l]);
        }
        head[0][l] += field[2] * d.warmth_slope[0][l];
        head[1][l] += field[2] * d.warmth_slope[1][l];
        let edge = |px: f32, py: f32| {
            let (dx, dy) = (px - lawn.x[l], py - lawn.y[l]);
            let r = (dx * dx + dy * dy).sqrt().max(1e-6);
            let inside = 0.5 - (r - lawn.radius[l]) / crate::dish::EDGE;
            let ramp = if (0.0..1.0).contains(&inside) { -lawn.density[l] / crate::dish::EDGE } else { 0.0 };
            (dx / r, dy / r, r > lawn.radius[l], ramp, 1.0 / crate::dish::SMELL_REACH + 0.5 / r)
        };
        let (ux, uy, outside, ramp, fall) = edge(x[l], y[l]);
        let g = meal * ramp + if outside { -field[1] * now[1][l] * fall } else { 0.0 };
        head[0][l] += g * ux;
        head[1][l] += g * uy;
        let (cx, cy) = (was.center[0][l], was.center[1][l]);
        let (ux, uy, _, ramp, _) = edge(cx, cy);
        let g = got(Sense::Lawn, 0.0) * ramp;
        body.center[0][l] += g * ux;
        body.center[1][l] += g * uy;
        for (sense, px, py, out, drip) in
            [(Sense::Repellent, x[l], y[l], &mut head, d.drip[0][l]), (Sense::TailRepellent, tx[l], ty[l], &mut tail, d.drip[1][l])]
        {
            let (level, by) = bitter(d, px, py, l);
            let g = got(sense, level + drip);
            out[0][l] += g * by[0];
            out[1][l] += g * by[1];
        }
        let bend = (was.angle[0][l] - was.angle[LINKS - 1][l]) / LINK / 100.0;
        let g = got(Sense::Stretch, bend) / LINK / 100.0;
        body.angle[0][l] += g;
        body.angle[LINKS - 1][l] -= g;
    }
    hang(was, &head, &tail, body);
}
