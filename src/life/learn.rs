//! Slopes of the score along every gene, by running a life backwards. For training only.
//!
//! Where the real score counts events or goes flat, the slope comes from a smooth stand-in: stride
//! rate from the phase of the bending wave, and backing time from soft thresholds. Everything else is
//! the slope of the score itself.
use super::*;
use crate::body::learn as body;
use crate::body::learn::{Pose, WantWave};
use crate::body::{LINK, MAX_CURVATURE, joint_stiffness};
use crate::brain::learn::{Slopes, View, Want};
use crate::brain::{Anatomy, MUSCLES, NEURONS, SENSES, Sense};
use crate::lanes::Noise;

struct Shot {
    tired: [Lanes; NEURONS],
    pull: [Lanes; JOINTS],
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
    head: [Lanes; 2],
    used_to: [Lanes; 3],
    oxygen_was: Lanes,
    hunger: Lanes,
    food: Lanes,
    senses: [Lanes; SENSES],
    speed: Lanes,
    noise: Noise<LANES>,
}

impl Shot {
    fn of(w: &Worm<LANES>) -> Self {
        let (pull, tension) = w.mind.pull();
        Self {
            tired: w.mind.tired(),
            pull,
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
            head: w.body.head,
            used_to: w.used_to,
            oxygen_was: w.oxygen_was,
            hunger: w.hunger,
            food: w.food,
            senses: w.senses,
            speed: w.body.speed,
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
pub fn prices() -> [f32; TERMS] {
    std::array::from_fn(|i| {
        let mut v = [0.0; TERMS];
        v[i] = 1.0;
        Score::from_values(v).total(1.0)
    })
}

/// The same dish with everything flipped to the worm's other side. Averaged over both, a bias to
/// one side gains nothing, and what is left is steering.
pub fn mirror(s: &Setup) -> Setup {
    let mut dish = s.dish.clone();
    for l in 0..LANES {
        let (c, n) = ((2.0 * s.heading[l]).cos(), (2.0 * s.heading[l]).sin());
        let flip = |x: &mut f32, y: &mut f32| (*x, *y) = (c * *x + n * *y, n * *x - c * *y);
        for b in [&mut dish.salt[0], &mut dish.repellent[0]] {
            flip(&mut b.x[l], &mut b.y[l]);
        }
        flip(&mut dish.lawn[0].x[l], &mut dish.lawn[0].y[l]);
        let [x, y] = &mut dish.warmth_slope;
        flip(&mut x[l], &mut y[l]);
    }
    Setup { dish, ..*s }
}

/// What to teach.
pub struct Aim {
    pub price: [f32; TERMS],
    /// How much of a slope survives each step on its way back through the brain and the bends of
    /// the body. Position and heading are never faded, since nothing in them decays.
    pub keep: f32,
    /// Weight of each worm in everything but its goal, its flight and its feeding.
    pub say: Lanes,
}

impl Aim {
    /// Worms with a goal learn only that, and the rest speak for them on how to move. Slopes of
    /// movement are alike in every dish, while those of a goal are large and noisy.
    pub fn split(keep: f32) -> Self {
        Self { price: prices(), keep, say: TASKS.map(|t| if matches!(t, Salt | Food | Heat) { 0.0 } else { 2.0 }) }
    }
}

/// What the loss wants of each worm at each moment, filled in once the whole life is known.
struct Plan {
    /// Of filtered speed: always, only when not reacting, near and clear of repellent, around pokes.
    travel: Lanes,
    back: Lanes,
    pace: Lanes,
    near: Lanes,
    clear: Lanes,
    calm: [Lanes; 2],
    jolt: [Lanes; 2],
    goal: Lanes,
    eat: Lanes,
    rest: Lanes,
    whole: [[Lanes; 2]; 4],
    /// Of every moment's share of a clean wave.
    wave: Lanes,
    /// Of the phase of the bending wave, from joints a quarter wave apart, and their mean bends.
    phase: Lanes,
    rest_bend: [Lanes; 2],
    turn: Lanes,
    kink: [Lanes; JOINTS],
}

/// Slope of the priced score along each gene, for each worm.
pub fn study(a: &Anatomy, genes: &[f32], set: &Setup, seconds: f32, aim: &Aim) -> Vec<Lanes> {
    let b = &a.compile(genes);
    let d = &set.dish;
    let mut w = Worm::new([0.0; LANES], [0.0; LANES], set.heading, d, set.seed);
    w.hunger = set.hunger;
    let steps = (seconds / DT) as usize;
    let mut shots = Vec::with_capacity(steps + 1);
    shots.push(Shot::of(&w));
    for k in 0..steps {
        let t = k as f32 * DT;
        for side in 0..2 {
            w.poke[side] = map(|l| if (0.0..0.5).contains(&(t - set.pokes[side][l])) { 1.0 } else { 0.0 });
        }
        w.step(b, d);
        shots.push(Shot::of(&w));
    }
    let far = shots.iter().flat_map(|s| (0..LANES).map(|l| s.center[0][l].hypot(s.center[1][l]))).fold(0.0, f32::max);
    assert!(far < d.wall - 1.0, "slopes know nothing of the wall");
    let track = Track::of(&shots);
    let plan = plan(&shots, &track, set, seconds, aim);
    let mut slopes = Slopes::new(b);
    rewind(b, &shots, &track, set, seconds, aim, &plan, &mut slopes);
    a.gene_slopes(genes, b, &slopes)
}

/// Running views of how a worm moves, as `live` keeps them.
struct Track {
    slow: Lanes,
    drift: Lanes,
    wave: Wave<LANES>,
}

impl Track {
    fn of(shots: &[Shot]) -> Vec<Self> {
        let (mut slow, mut drift, mut wave) = ([0.0; LANES], [0.0; LANES], Wave::new());
        shots
            .windows(2)
            .map(|s| {
                slow = map(|l| slow[l] + DT / 0.5 * (s[1].speed[l] - slow[l]));
                drift = map(|l| drift[l] + DT / 1.5 * (s[1].speed[l] - drift[l]));
                wave.watch(&s[0].curvature, &s[1].curvature, 1.0 - DT / 1.0);
                Self { slow, drift, wave }
            })
            .collect()
    }

    fn backing(&self, l: usize) -> bool {
        self.drift[l] < -0.03 && self.wave.overall(l) < -0.3
    }

    /// Slopes along drift and wave of a soft version of `backing`.
    fn soft_backing(&self, l: usize) -> (f32, f32) {
        let step = |x: f32| (0.5 + 0.5 * x / (1.0 + x.abs()), 0.5 / (1.0 + x.abs()).powi(2));
        let (a, da) = step((-0.03 - self.drift[l]) / 0.03);
        let (b, db) = step((-0.3 - self.wave.overall(l)) / 0.2);
        (-da / 0.03 * b, -a * db / 0.2)
    }
}

const WATCH: [usize; 4] = [2, 7, 12, 17];
/// About a quarter wave apart, around the joint whose strides are counted.
const QUARTER: [usize; 2] = [10, 14];

fn first_scored(steps: usize) -> usize {
    (0..steps).find(|&k| k as f32 * DT >= SETTLE).unwrap()
}

fn dose(set: &Setup, s: &Shot, l: usize) -> f32 {
    let b = &set.dish.repellent[0];
    let r2 = (s.head[0][l] - b.x[l]).powi(2) + (s.head[1][l] - b.y[l]).powi(2);
    (-r2 * b.tight[l]).exp()
}

fn facing(s: &Shot, l: usize) -> f32 {
    let x: f32 = s.cos.iter().map(|c| c[l]).sum();
    let y: f32 = s.sin.iter().map(|c| c[l]).sum();
    y.atan2(x)
}

fn reacting(set: &Setup, t: f32, l: usize) -> bool {
    (0..2).any(|p| (0.3..3.5).contains(&(t - set.pokes[p][l])))
}

fn plan(shots: &[Shot], track: &[Track], set: &Setup, seconds: f32, aim: &Aim) -> Plan {
    let [crawl, salt, food, repellent, heat, front, back, pump, wander, graze, rhythm, whole, wave, straight, _] = aim.price;
    let steps = track.len();
    let first = first_scored(steps);
    let n = steps as f32 - SETTLE / DT;
    let z = [0.0f32; LANES];
    let mut p = Plan {
        travel: z, back: z, pace: z, near: z, clear: z, calm: [z; 2], jolt: [z; 2], goal: z, eat: z, rest: z,
        whole: [[z; 2]; 4], wave: z, phase: z, rest_bend: [z; 2], turn: z, kink: [z; JOINTS],
    };
    let after = |f: &mut dyn FnMut(usize, f32, &Shot)| (first..steps).for_each(|k| f(k, k as f32 * DT, &shots[k + 1]));
    let count = |t: Task| TASKS.iter().filter(|&&x| x == t).count() as f32;
    let crawlers = LANES as f32 - count(Food) - count(Graze);
    for l in 0..LANES {
        let (task, say) = (TASKS[l], aim.say[l]);
        let (mut back_time, mut pace, mut on, mut turned, mut late) = (0.0, 0.0, 0.0, 0.0f32, 0.0);
        let mut last = facing(&shots[first + 1], l);
        let mut sums = [[(0.0f32, 0.0f32); 2]; 3];
        after(&mut |k, t, s| {
            let v = track[k].slow[l];
            back_time += if track[k].backing(l) { 1.0 } else { 0.0 };
            pace += v.abs();
            on += s.food[l];
            late += if t > 0.6 * seconds { 1.0 } else { 0.0 };
            let f = facing(s, l);
            turned += (f - last + 1.5 * TAU).rem_euclid(TAU) - 0.5 * TAU;
            last = f;
            let put = |e: &mut (f32, f32)| *e = (e.0 + v, e.1 + 1.0);
            if task == Repellent {
                put(&mut sums[2][if dose(set, s, l) > 0.15 { 1 } else { 0 }]);
            }
            for side in 0..2 {
                match t - set.pokes[side][l] {
                    x if (-2.0..0.0).contains(&x) => put(&mut sums[side][0]),
                    x if (0.5..3.0).contains(&x) => put(&mut sums[side][1]),
                    _ => {}
                }
            }
        });
        if task != Food && task != Graze {
            p.travel[l] = say * crawl / crawlers / n / CRUISE;
            if back_time / n > BACKING {
                p.back[l] -= say * 2.0 * crawl / crawlers / n;
            }
        }
        if task == Bare {
            p.back[l] -= wander / count(Bare) / n / BACKING * (back_time / n - BACKING).signum();
        }
        if task == Graze {
            let want = CRUISE * (FED_PACE + (STARVED_PACE - FED_PACE) * set.hunger[l]);
            p.pace[l] = -graze / count(Graze) * (pace / n / want).ln().signum() / pace.max(1e-3 * n);
        }
        p.goal[l] = match task {
            Salt => salt / count(Salt),
            Food => food / count(Food),
            Heat => heat / count(Heat),
            _ => 0.0,
        } / late / set.start[l];
        let shift = |e: [(f32, f32); 2], full: f32, weight: f32| {
            if e[0].1 < 50.0 || e[1].1 < 50.0 {
                return (0.0, 0.0);
            }
            let x = (e[1].0 / e[1].1 - e[0].0 / e[0].1) / full;
            if x.abs() >= 1.0 { (0.0, 0.0) } else { (-weight / full / e[0].1, weight / full / e[1].1) }
        };
        if task == Repellent {
            (p.clear[l], p.near[l]) = shift(sums[2], -1.5 * CRUISE, repellent / count(Repellent));
        }
        if task == Touch {
            (p.calm[0][l], p.jolt[0][l]) = shift(sums[0], -2.0 * CRUISE, front / count(Touch));
            (p.calm[1][l], p.jolt[1][l]) = shift(sums[1], 0.5 * CRUISE, back / count(Touch));
        }
        if task == Graze && on > 100.0 {
            p.eat[l] = pump * 8.0 / on / LANES as f32;
        }
        p.rest[l] = -say * pump / (n - on).max(1.0) / LANES as f32;

        let spread = WATCH.map(|j| {
            let (mut sum, mut square) = (0.0, 0.0);
            after(&mut |_, _, s| {
                sum += s.curvature[j][l];
                square += s.curvature[j][l].powi(2);
            });
            (sum / n, (square / n - (sum / n).powi(2)).max(1e-6).sqrt())
        });
        let least = (0..4).min_by(|&a, &b| spread[a].1.total_cmp(&spread[b].1)).unwrap();
        if spread[least].1 < 5.0 {
            p.whole[least][1][l] = say * whole / LANES as f32 / 5.0 / (n * spread[least].1);
        }
        for i in 0..4 {
            p.whole[i][0][l] = spread[i].0;
        }
        p.wave[l] = say * wave / LANES as f32 / (n * PARTS as f32);
        if task != Food && task != Graze {
            let (mut strides, mut lean, mut bent) = (0.0f32, 0.0f32, false);
            after(&mut |_, _, s| {
                let c = s.curvature[12][l];
                lean += DT / 3.0 * (c - lean);
                if !bent && c - lean > 1.0 {
                    bent = true;
                    strides += 1.0;
                } else if c - lean < -1.0 {
                    bent = false;
                }
                for (i, &j) in QUARTER.iter().enumerate() {
                    p.rest_bend[i][l] += s.curvature[j][l] / n;
                }
            });
            let off = ((strides / (n * DT)).max(0.03) / STRIDE).ln();
            // A nudge to the phase lasts, so counting it at every moment is right once each count
            // carries only the share that fades in one step.
            p.phase[l] = -say * rhythm / crawlers * (off / 0.1).clamp(-1.0, 1.0) / TAU / strides.max(1.0)
                * (1.0 - aim.keep);
        }
        if matches!(task, Touch | Bare | Graze) {
            let loops = turned.abs() / TAU * 60.0 / (n * DT);
            if loops > LOOPS {
                p.turn[l] = -straight * turned.signum() * 60.0 / TAU / (n * DT) / 6.0;
            }
        }
        for j in 0..JOINTS {
            let mut sum = 0.0;
            after(&mut |_, _, s| sum += s.curvature[j][l]);
            p.kink[j][l] = -say * straight * sum.signum() / n / 5.0 / (JOINTS * LANES) as f32;
        }
    }
    p
}

/// What the loss wants of the parts of a worm outside brain and body.
struct Rest {
    used_to: [Lanes; 3],
    oxygen_was: Lanes,
    slow: Lanes,
    drift: Lanes,
    wave: WantWave<LANES>,
}

fn rewind(
    b: &Brain, shots: &[Shot], track: &[Track], set: &Setup, seconds: f32, aim: &Aim, p: &Plan,
    slopes: &mut Slopes<LANES>,
) {
    let steps = track.len();
    let first = first_scored(steps);
    let z = [0.0f32; LANES];
    let d = &set.dish;
    let stiff = joint_stiffness();
    let effort = aim.price[TERMS - 1] / (LANES as f32 * seconds);
    let mut mind = Want::<LANES>::default();
    let mut body = body::Want { angle: [z; LINKS], center: [z; 2] };
    let mut rest = Rest { used_to: [z; 3], oxygen_was: z, slow: z, drift: z, wave: WantWave::new() };
    for k in (0..steps).rev() {
        let (was, now) = (&shots[k], &shots[k + 1]);
        let t = k as f32 * DT;
        let mut bend = [z; JOINTS];
        let mut before = [z; JOINTS];
        let mut way = [z; PARTS];
        if k >= first {
            for l in 0..LANES {
                let v = track[k].slow[l];
                let mut want = p.pace[l] * v.signum();
                if v.abs() < CRUISE && !reacting(set, t, l) {
                    want += p.travel[l] * v.signum();
                }
                if TASKS[l] == Repellent {
                    want += if dose(set, now, l) > 0.15 { p.near[l] } else { p.clear[l] };
                }
                for side in 0..2 {
                    match t - set.pokes[side][l] {
                        x if (-2.0..0.0).contains(&x) => want += p.calm[side][l],
                        x if (0.5..3.0).contains(&x) => want += p.jolt[side][l],
                        _ => {}
                    }
                }
                rest.slow[l] += want;
                mind.organ[0][l] += p.eat[l] * now.food[l] + p.rest[l] * (1.0 - now.food[l]);
                for (i, &j) in WATCH.iter().enumerate() {
                    bend[j][l] += p.whole[i][1][l] * (now.curvature[j][l] - p.whole[i][0][l]);
                }
                let going = if track[k].drift[l] < 0.0 { -1.0 } else { 1.0 };
                let (along_drift, along_wave) = track[k].soft_backing(l);
                rest.drift[l] += p.back[l] * along_drift;
                for w in &mut way {
                    w[l] = p.wave[l] * going + p.back[l] * along_wave / PARTS as f32;
                }
                let [x, y]: [f32; 2] = std::array::from_fn(|i| now.curvature[QUARTER[i]][l] - p.rest_bend[i][l]);
                let ahead = if track[k].wave.overall(l) < 0.0 { -1.0 } else { 1.0 } * p.phase[l] / (x * x + y * y + 1.0);
                bend[QUARTER[0]][l] -= ahead * y;
                bend[QUARTER[1]][l] += ahead * x;
                for j in 0..JOINTS {
                    bend[j][l] += p.kink[j][l];
                }
                if t > 0.6 * seconds {
                    let (x, y) = (now.center[0][l], now.center[1][l]);
                    let toward = |bx: f32, by: f32, edge: f32| {
                        let r = (x - bx).hypot(y - by).max(1e-3);
                        if r > edge && r - edge < set.start[l] { [(bx - x) / r, (by - y) / r] } else { [0.0; 2] }
                    };
                    let dir = match TASKS[l] {
                        Salt => toward(d.salt[0].x[l], d.salt[0].y[l], 0.0),
                        Food => toward(d.lawn[0].x[l], d.lawn[0].y[l], d.lawn[0].radius[l]),
                        Heat => {
                            let [sx, sy] = [d.warmth_slope[0][l], d.warmth_slope[1][l]];
                            let over = d.warmth[l] + sx * x + sy * y - HOME;
                            if over > 0.0 && over < set.start[l] { [-sx, -sy] } else { [0.0; 2] }
                        }
                        _ => [0.0; 2],
                    };
                    body.center[0][l] += p.goal[l] * dir[0];
                    body.center[1][l] += p.goal[l] * dir[1];
                }
                if k == first || k + 1 == steps {
                    let sign = if k == first { -1.0 } else { 1.0 };
                    let x: f32 = now.cos.iter().map(|c| c[l]).sum();
                    let y: f32 = now.sin.iter().map(|c| c[l]).sum();
                    for i in 0..LINKS {
                        body.angle[i][l] +=
                            sign * p.turn[l] * (x * now.cos[i][l] + y * now.sin[i][l]) / (x * x + y * y);
                    }
                }
            }
        }
        let speed: Lanes = map(|l| DT / 0.5 * rest.slow[l] + DT / 1.5 * rest.drift[l]);
        for l in 0..LANES {
            rest.slow[l] *= 1.0 - DT / 0.5;
            rest.drift[l] *= 1.0 - DT / 1.5;
        }
        rest.wave.way(&track[k].wave, &way);
        rest.wave.back(&was.curvature, &now.curvature, 1.0 - DT / 1.0, &mut bend, &mut before);

        let mut tug = [z; JOINTS];
        for j in 0..JOINTS {
            let e = effort * stiff[j] * LINK * LINK * MAX_CURVATURE;
            for l in 0..LANES {
                let pull = now.pull[j][l];
                let moved = now.curvature[j][l] - was.curvature[j][l];
                let on = if pull * moved > 0.0 { e * aim.say[l] } else { 0.0 };
                tug[j][l] = on * moved;
                bend[j][l] += on * pull;
                before[j][l] -= on * pull;
            }
        }
        unbend(&bend, &mut body.angle);
        let (pull, tension) = body::back(&was.pose(), &now.pose(), &now.tension, &d.drag, &stiff, DT, &mut body, &speed);
        for j in 0..JOINTS {
            for l in 0..LANES {
                tug[j][l] += pull[j][l];
            }
        }
        mind.pull(&tug, &tension);
        let (senses, felt) = mind.back(
            b, &was.view(), &now.view(), &now.senses, &was.curvature, &mut was.noise.clone(), k as u32, slopes,
        );
        for j in 0..JOINTS {
            for l in 0..LANES {
                before[j][l] += felt[j][l];
            }
        }
        unbend(&before, &mut body.angle);
        sense_back(b, was, d, &senses, &mut rest, &mut body, &mut mind, slopes);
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

/// `Worm::sense` run backwards. Hunger is taken as given.
fn sense_back(
    b: &Brain, was: &Shot, d: &Dish<LANES, 1>, want: &[Lanes; SENSES], rest: &mut Rest, body: &mut body::Want<LANES>,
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
    let oxygen = Dish::<LANES, 1>::oxygen(&food);
    let (mut head, mut tail) = ([[0.0f32; LANES]; 2], [[0.0f32; LANES]; 2]);
    let (salt, lawn, bad) = (&d.salt[0], &d.lawn[0], &d.repellent[0]);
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

        let (dx, dy) = (x[l] - salt.x[l], y[l] - salt.y[l]);
        let g = -2.0 * salt.tight[l] * field[0] * (now[0][l] - d.salt_base[l]);
        head[0][l] += g * dx + field[2] * d.warmth_slope[0][l];
        head[1][l] += g * dy + field[2] * d.warmth_slope[1][l];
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
        for (sense, px, py, out) in
            [(Sense::Repellent, x[l], y[l], &mut head), (Sense::TailRepellent, tx[l], ty[l], &mut tail)]
        {
            let (dx, dy) = (px - bad.x[l], py - bad.y[l]);
            let level = bad.peak[l] * (-(dx * dx + dy * dy) * bad.tight[l]).exp();
            let g = -2.0 * bad.tight[l] * level * got(sense, level);
            out[0][l] += g * dx;
            out[1][l] += g * dy;
        }
        let bend = (was.angle[0][l] - was.angle[LINKS - 1][l]) / LINK / 100.0;
        let g = got(Sense::Stretch, bend) / LINK / 100.0;
        body.angle[0][l] += g;
        body.angle[LINKS - 1][l] -= g;
    }
    // The head hangs off the center, and the tail off the head.
    for i in 0..LINKS {
        let arm = LINK / LINKS as f32 * ((LINKS - i) as f32 - 0.5);
        for l in 0..LANES {
            let (nx, ny) = (-was.sin[i][l], was.cos[i][l]);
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
