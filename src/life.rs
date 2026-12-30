//! One minute in 16 dishes: what a genome is scored on.
use crate::body::{AGAR, JOINTS, LINK, LINKS, MAX_CURVATURE, PARTS, WATER, Wave, joint_stiffness};
use crate::brain::{Brain, DT};
use crate::dish::{Blob, Dish, PLATE};
use crate::lanes::{F, map};
use crate::rng::Mt;
use crate::worm::{HOME, Worm};
use std::f32::consts::TAU;

pub const LANES: usize = 16;
type Lanes = F<LANES>;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Task {
    Salt,
    Food,
    /// Already on a wide lawn.
    Graze,
    Repellent,
    Heat,
    Touch,
    Bare,
}
use Task::*;

pub const TASKS: [Task; LANES] = [
    Salt, Salt, Salt, Food, Food, Food, Graze, Graze, Repellent, Repellent, Heat, Heat, Touch, Touch, Bare, Bare,
];

pub const TERMS: usize = 15;
/// What a nanojoule per second of muscle work costs in score.
const WORK_PRICE: f32 = 0.08;
/// Roberts et al. 2016, controls: 0.26 to 0.36 strides a second on bare agar.
const STRIDE: f32 = 0.31;

/// Sums over the lanes of each task, each roughly -1 to 1.
#[derive(Clone, Copy, Default, Debug)]
pub struct Score {
    pub crawl: f32,
    pub salt: f32,
    pub food: f32,
    pub repellent: f32,
    pub heat: f32,
    pub front: f32,
    pub back: f32,
    pub pump: f32,
    pub wander: f32,
    pub graze: f32,
    /// Closeness to the measured stride rate, 0 is exact.
    pub rhythm: f32,
    /// How much the least active part of the body bends.
    pub whole: f32,
    /// Whether bends travel along the body the way that drives its motion, 1 is a clean wave.
    pub wave: f32,
    /// 0 for a worm that neither circles nor holds a fixed bend, negative otherwise.
    pub straight: f32,
    /// Mechanical work by the muscles, nJ/s.
    pub work: f32,
}

impl Score {
    pub fn total(&self, seeking: f32) -> f32 {
        2.0 * self.crawl + 0.6 * self.rhythm + self.whole + self.wave + self.straight - WORK_PRICE * self.work
            + seeking
                * (1.5 * self.salt
                    + 2.0 * self.food
                    + self.repellent
                    + self.heat
                    + self.front
                    + 0.5 * self.back
                    + 0.5 * self.pump
                    + self.wander
                    + self.graze)
    }

    pub fn names() -> [&'static str; TERMS] {
        ["crawl", "salt", "food", "repellent", "heat", "front", "back", "pump", "wander", "graze", "rhythm", "whole", "wave", "straight", "work"]
    }

    pub fn values(&self) -> [f32; TERMS] {
        [
            self.crawl, self.salt, self.food, self.repellent, self.heat, self.front, self.back, self.pump,
            self.wander, self.graze, self.rhythm, self.whole, self.wave, self.straight, self.work,
        ]
    }

    pub fn from_values(v: [f32; TERMS]) -> Self {
        let [crawl, salt, food, repellent, heat, front, back, pump, wander, graze, rhythm, whole, wave, straight, work] = v;
        Self { crawl, salt, food, repellent, heat, front, back, pump, wander, graze, rhythm, whole, wave, straight, work }
    }
}

pub struct Setup {
    pub dish: Dish<LANES, 1>,
    pub heading: Lanes,
    start: Lanes,
    pokes: [[f32; LANES]; 2],
    pub hunger: Lanes,
    seed: u32,
}

/// Forward speed worth full marks, mm/s. Roberts et al. 2016 measured 0.16 to 0.24.
const CRUISE: f32 = 0.22;
const SETTLE: f32 = 4.0;
/// Share of the time real worms spend backing up (Roberts et al. 2016).
const BACKING: f32 = 0.16;
/// Full circles a minute that go unpunished. A guess: worms do drift in wide arcs.
const LOOPS: f32 = 0.3;
/// Speed on a lawn next to off it. Sawin et al. 2000 show full worms slowing and starved worms
/// slowing much more; these two ratios are my reading of their figure 1.
const FED_PACE: f32 = 0.65;
const STARVED_PACE: f32 = 0.3;

pub fn setup(seed: u32) -> Setup {
    let mut r = Mt::new(seed);
    let mut u = |lo: f32, hi: f32| lo + (hi - lo) * r.uniform() as f32;
    let mut dish = Dish::blank();
    let mut heading = [0.0; LANES];
    let mut start = [1.0; LANES];
    let mut pokes = [[1e9; LANES]; 2];
    let blob = |b: &mut Blob<LANES>, l: usize, d: f32, a: f32, peak: f32, sigma: f32| {
        b.x[l] = d * a.cos();
        b.y[l] = d * a.sin();
        b.peak[l] = peak;
        b.tight[l] = 1.0 / (2.0 * sigma * sigma);
    };
    for l in 0..LANES {
        heading[l] = u(0.0, TAU);
        let away = u(0.0, TAU);
        match TASKS[l] {
            Salt => {
                start[l] = u(3.0, 5.0);
                blob(&mut dish.salt[0], l, start[l], away, u(30.0, 80.0), u(2.0, 3.5));
            }
            Food => {
                let w = &mut dish.lawn[0];
                w.radius[l] = u(1.0, 1.5);
                w.density[l] = u(0.7, 1.0);
                start[l] = u(2.0, 4.0);
                let d = start[l] + w.radius[l];
                w.x[l] = d * away.cos();
                w.y[l] = d * away.sin();
            }
            Graze => {
                dish.lawn[0].radius[l] = 8.0;
                dish.lawn[0].density[l] = u(0.8, 1.0);
            }
            Repellent => blob(&mut dish.repellent[0], l, u(2.0, 3.0), heading[l] + u(-0.4, 0.4), 1.0, 0.7),
            Heat => {
                let slope = u(0.3, 0.6);
                start[l] = u(1.5, 2.5);
                dish.warmth[l] = HOME + start[l];
                dish.warmth_slope[0][l] = slope * away.cos();
                dish.warmth_slope[1][l] = slope * away.sin();
            }
            Touch => {
                let first = u(10.0, 16.0);
                let second = first + u(12.0, 18.0);
                let front = l % 2;
                pokes[front][l] = first;
                pokes[1 - front][l] = second;
            }
            Bare => {}
        }
    }
    let mut hunger: Lanes = std::array::from_fn(|_| u(0.0, 1.0));
    for (n, l) in (0..LANES).filter(|&l| TASKS[l] == Graze).enumerate() {
        hunger[l] = n as f32;
    }
    Setup { dish, heading, start, pokes, hunger, seed }
}

pub fn live(b: &Brain, set: &Setup, seconds: f32) -> Score {
    let d = &set.dish;
    let mut w = Worm::new([0.0; LANES], [0.0; LANES], set.heading, d, set.seed);
    w.hunger = set.hunger;
    let steps = (seconds / DT) as usize;
    let mut slow = [0.0f32; LANES];
    let (mut travel, mut goal, mut late, mut back_time) = ([0.0f32; LANES], [0.0; LANES], [0.0; LANES], [0.0; LANES]);
    let (mut pump_on, mut pump_off, mut on) = ([0.0f32; LANES], [0.0f32; LANES], [0.0f32; LANES]);
    let mut pace = [0.0f32; LANES];
    // Speed just before and just after each poke, and near the repellent and away from it.
    let mut calm = [[(0.0f32, 0.0f32); LANES]; 2];
    let mut jolt = [[(0.0f32, 0.0f32); LANES]; 2];
    let mut near = [(0.0f32, 0.0f32); LANES];
    let mut clear = [(0.0f32, 0.0f32); LANES];
    let mut way = 0.0f32;
    let mut recent = Wave::<LANES>::new();
    let mut drift = [0.0f32; LANES];
    let mut turned = [0.0f32; LANES];
    let mut facing = [f32::NAN; LANES];
    let mut kink = [[0.0f32; LANES]; JOINTS];
    let mut work = 0.0;
    let stiff = joint_stiffness();
    let mut strides = [0.0f32; LANES];
    let mut bent = [false; LANES];
    let mut lean = [0.0f32; LANES];
    let watch = [2, 7, 12, 17];
    let mut bend = [[0.0f32; LANES]; 4];
    let mut bend2 = [[0.0f32; LANES]; 4];
    for k in 0..steps {
        let t = k as f32 * DT;
        for side in 0..2 {
            w.poke[side] = map(|l| if (0.0..0.5).contains(&(t - set.pokes[side][l])) { 1.0 } else { 0.0 });
        }
        let before = w.body.curvature;
        w.step(b, d);
        let pull = w.mind.pull();
        for j in 0..JOINTS {
            let k = stiff[j] * LINK * LINK * MAX_CURVATURE;
            for l in 0..LANES {
                work += (k * pull[j][l] * (w.body.curvature[j][l] - before[j][l])).max(0.0);
            }
        }
        for l in 0..LANES {
            slow[l] += DT / 0.5 * (w.body.speed[l] - slow[l]);
            drift[l] += DT / 1.5 * (w.body.speed[l] - drift[l]);
        }
        recent.watch(&before, &w.body.curvature, 1.0 - DT / 1.0);
        if t < SETTLE {
            continue;
        }
        for l in 0..LANES {
            let going = if drift[l] < 0.0 { -1.0 } else { 1.0 };
            way += going * (0..PARTS).map(|p| recent.way(p, l)).sum::<f32>();
        }
        let [cx, cy] = &w.body.center;
        for (n, &j) in watch.iter().enumerate() {
            for l in 0..LANES {
                let c = w.body.curvature[j][l];
                bend[n][l] += c;
                bend2[n][l] += c * c;
            }
        }
        for j in 0..JOINTS {
            for l in 0..LANES {
                kink[j][l] += w.body.curvature[j][l];
            }
        }
        for l in 0..LANES {
            lean[l] += DT / 3.0 * (w.body.curvature[12][l] - lean[l]);
            let c = w.body.curvature[12][l] - lean[l];
            if !bent[l] && c > 1.0 {
                bent[l] = true;
                strides[l] += 1.0;
            } else if c < -1.0 {
                bent[l] = false;
            }
        }
        for l in 0..LANES {
            let [mut fx, mut fy] = [0.0, 0.0];
            for i in 0..LINKS {
                fx += w.body.cos[i][l];
                fy += w.body.sin[i][l];
            }
            let f = fy.atan2(fx);
            if !facing[l].is_nan() {
                turned[l] += (f - facing[l] + 1.5 * TAU).rem_euclid(TAU) - 0.5 * TAU;
            }
            facing[l] = f;
            let since = [t - set.pokes[0][l], t - set.pokes[1][l]];
            let reacting = since.iter().any(|s| (0.3..3.5).contains(s));
            if !reacting {
                travel[l] += slow[l].abs().min(CRUISE);
            }
            // Backing up means the wave itself runs tail to head. Rocking does not count.
            if drift[l] < -0.03 && recent.overall(l) < -0.3 {
                back_time[l] += 1.0;
            }
            pace[l] += slow[l].abs();
            let share = if t > 0.6 * seconds { 1.0 } else { 0.0 };
            late[l] += share;
            match TASKS[l] {
                Salt => {
                    let b = &d.salt[0];
                    let far = (cx[l] - b.x[l]).hypot(cy[l] - b.y[l]);
                    goal[l] += share * (1.0 - far / set.start[l]).max(0.0);
                }
                Food => {
                    let q = &d.lawn[0];
                    let far = ((cx[l] - q.x[l]).hypot(cy[l] - q.y[l]) - q.radius[l]).max(0.0);
                    goal[l] += share * (1.0 - far / set.start[l]).max(0.0);
                }
                Repellent => {
                    let b = &d.repellent[0];
                    let r2 = (w.body.head[0][l] - b.x[l]).powi(2) + (w.body.head[1][l] - b.y[l]).powi(2);
                    let dose = (-r2 * b.tight[l]).exp();
                    let e = if dose > 0.15 { &mut near[l] } else { &mut clear[l] };
                    *e = (e.0 + slow[l], e.1 + 1.0);
                }
                Heat => {
                    let now = d.warmth[l] + d.warmth_slope[0][l] * cx[l] + d.warmth_slope[1][l] * cy[l];
                    goal[l] += share * (1.0 - (now - HOME).max(0.0) / set.start[l]).max(0.0);
                }
                Touch => {
                    for side in 0..2 {
                        let e = match since[side] {
                            x if (-2.0..0.0).contains(&x) => &mut calm[side][l],
                            x if (0.5..3.0).contains(&x) => &mut jolt[side][l],
                            _ => continue,
                        };
                        *e = (e.0 + slow[l], e.1 + 1.0);
                    }
                }
                Graze | Bare => {}
            }
            let f = w.food[l];
            on[l] += f;
            pump_on[l] += f * w.mind.organ[0][l];
            pump_off[l] += (1.0 - f) * w.mind.organ[0][l];
        }
    }
    let steps = steps as f32 - SETTLE / DT;
    let mean = |t: Task, v: &dyn Fn(usize) -> f32| {
        let ls = (0..LANES).filter(|&l| TASKS[l] == t);
        ls.clone().map(v).sum::<f32>() / ls.count() as f32
    };
    let average = |e: (f32, f32)| e.0 / e.1;
    // Compared with the same worm a moment earlier, so blind crawling scores 0.
    let shift = |before: (f32, f32), after: (f32, f32), full: f32| {
        if before.1 < 50.0 || after.1 < 50.0 { 0.0 } else { ((average(after) - average(before)) / full).clamp(-1.0, 1.0) }
    };
    let mut pump = 0.0;
    for l in 0..LANES {
        let resting = pump_off[l] / (steps - on[l]).max(1.0);
        let eating = if on[l] > 100.0 { pump_on[l] / on[l] } else { 0.0 };
        pump += (eating * if TASKS[l] == Graze { 8.0 } else { 0.0 } - resting) / LANES as f32;
    }
    let crawling = (0..LANES).filter(|&l| TASKS[l] != Food && TASKS[l] != Graze);
    Score {
        // Backing up is as good as going forward, up to the share real worms do.
        crawl: crawling.clone().map(|l| travel[l] / steps / CRUISE - 2.0 * (back_time[l] / steps - BACKING).max(0.0)).sum::<f32>() / crawling.clone().count() as f32,
        salt: mean(Salt, &|l| goal[l] / late[l]),
        food: mean(Food, &|l| goal[l] / late[l]),
        repellent: mean(Repellent, &|l| shift(clear[l], near[l], -1.5 * CRUISE)),
        heat: mean(Heat, &|l| goal[l] / late[l]),
        front: mean(Touch, &|l| shift(calm[0][l], jolt[0][l], -2.0 * CRUISE)),
        back: mean(Touch, &|l| shift(calm[1][l], jolt[1][l], 0.5 * CRUISE)),
        pump,
        wander: mean(Bare, &|l| -((back_time[l] / steps - BACKING).abs() / BACKING).min(1.0)),
        graze: mean(Graze, &|l| {
            let want = CRUISE * (FED_PACE + (STARVED_PACE - FED_PACE) * set.hunger[l]);
            1.0 - (pace[l] / steps / want).max(0.05).ln().abs().min(1.5)
        }),
        rhythm: crawling
            .clone()
            .map(|l| -((strides[l] / (steps * DT)).max(0.03) / STRIDE).ln().abs().min(2.0))
            .sum::<f32>()
            / crawling.count() as f32,
        // The stiffest region decides, so a frozen head can't hide behind a lively tail.
        whole: (0..LANES)
            .map(|l| {
                (0..4)
                    .map(|n| {
                        let mean = bend[n][l] / steps;
                        ((bend2[n][l] / steps - mean * mean).max(0.0).sqrt() / 5.0).min(1.0)
                    })
                    .fold(1.0, f32::min)
            })
            .sum::<f32>()
            / LANES as f32,
        wave: way / LANES as f32 / (steps * PARTS as f32),
        straight: (0..LANES)
            .filter(|&l| matches!(TASKS[l], Touch | Bare | Graze))
            .map(|l| {
                let loops = turned[l].abs() / TAU * 60.0 / (steps * DT);
                -(loops - LOOPS).clamp(0.0, 1.0)
            })
            .sum::<f32>()
            / 6.0
            - (0..JOINTS * LANES).map(|i| (kink[i / LANES][i % LANES] / steps).abs() / 5.0).sum::<f32>()
                / (JOINTS * LANES) as f32,
        work: work / (LANES as f32 * seconds),
    }
}

pub fn plate_of(water: bool) -> Dish<LANES, 1> {
    let mut d = Dish::blank();
    let k = if water { WATER } else { AGAR };
    d.drag = [[k.along; LANES], [k.across; LANES]];
    d.wall = PLATE;
    d
}
