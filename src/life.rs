//! A life in 16 dishes: what a genome is scored on. For now only crawling and finding salt. Each
//! other skill comes back once the ones before it hold up.
use crate::body::{AGAR, JOINTS, LINKS, WATER};
use crate::brain::{Brain, DT};
use crate::dish::{Dish, PLATE};
use crate::lanes::F;
use crate::rng::Mt;
use crate::worm::Worm;
use std::f32::consts::TAU;

#[cfg(not(target_arch = "wasm32"))]
pub mod learn;

pub const LANES: usize = 16;
type Lanes = F<LANES>;

/// Dishes come in mirrored pairs, this many lanes apart. A worm that steers turns opposite ways in the
/// two, and one that merely curls turns the same way in both.
pub const PAIR: usize = LANES / 2;
/// Whether a dish has nothing in it. The rest have salt.
pub fn bare(l: usize) -> bool {
    l % PAIR < 2
}
const BARE: usize = 4;

/// The crawl of 12 wild-type worms filmed off food, as measured by `data/crawl.py`: how far each
/// joint bends per body length, head to tail, and where it is in the stride, in radians.
pub const BEND: [f32; JOINTS] = [
    8.0, 10.5, 10.5, 10.2, 9.8, 9.0, 8.2, 7.7, 7.3, 7.1, 6.7, 6.7, 6.8, 7.0, 6.8, 6.6, 6.3, 6.3, 6.3, 6.3, 6.2, 5.9,
    5.5, 5.2,
];
pub const PHASE: [f32; JOINTS] = [
    4.35, 3.97, 3.45, 3.02, 2.58, 2.21, 1.82, 1.45, 1.09, 0.76, 0.43, 0.0, -0.46, -0.89, -1.35, -1.78, -2.15, -2.54,
    -2.96, -3.39, -3.84, -4.21, -4.66, -4.86,
];
/// Strides per second.
pub const STRIDE: f32 = 0.55;
/// The crawl is compared over two strides at a time, free to start anywhere in the stride.
const WINDOW: usize = (2.0 / STRIDE / DT) as usize;
/// Turning is charged over stretches this long, so an early spin can't make up for later circling.
const STRETCH: usize = 3 * WINDOW;
const SETTLE: f32 = 2.0;
/// Share of a life after which being near the salt counts.
const LATE: f32 = 0.5;

/// Turning rate toward salt straight to one side, rad/s. Real worms' turning follows the sine of the
/// angle to the salt (Iino & Yoshida 2009). The size is a guess, about 8 degrees a second.
const STEER: f32 = 0.14;
/// Closer to the salt than this there is nothing to steer for, mm.
const THERE: f32 = 0.7;

pub const TERMS: usize = 5;

/// Means over the dishes each applies to.
#[derive(Clone, Copy, Default, Debug)]
pub struct Score {
    /// 1 for exactly the real crawl, 0 for lying still.
    pub shape: f32,
    /// 0 for a worm that favors neither side and goes straight on a bare plate, negative otherwise.
    pub straight: f32,
    /// Share of the way to the salt covered, 1 is on top of it.
    pub salt: f32,
    /// 0 for turning toward the salt as real worms do, -0.5 for never turning.
    pub steer: f32,
    /// Body lengths per second, headward. Not trained on. Real worms made 0.232.
    pub speed: f32,
}

impl Score {
    pub fn total(&self, seeking: f32) -> f32 {
        8.0 * self.shape + self.straight + seeking * (self.salt + 4.0 * self.steer)
    }

    pub fn names() -> [&'static str; TERMS] {
        ["shape", "straight", "salt", "steer", "speed"]
    }

    pub fn values(&self) -> [f32; TERMS] {
        [self.shape, self.straight, self.salt, self.steer, self.speed]
    }

    pub fn from_values([shape, straight, salt, steer, speed]: [f32; TERMS]) -> Self {
        Self { shape, straight, salt, steer, speed }
    }
}

pub struct Setup {
    pub dish: Dish<LANES, 1>,
    pub heading: Lanes,
    pub start: Lanes,
    seed: u32,
}

pub fn setup(seed: u32) -> Setup {
    let mut r = Mt::new(seed);
    let mut u = |lo: f32, hi: f32| lo + (hi - lo) * r.uniform() as f32;
    let mut dish = Dish::blank();
    let mut heading = [0.0; LANES];
    let mut start = [1.0; LANES];
    for l in 0..PAIR {
        // Plates differ: wetter or drier, softer or firmer.
        let grip = u(-1.0, 1.0).exp();
        let slip = grip * u(0.75, 1.25);
        let ahead = u(0.0, TAU);
        let (side, sigma) = (u(0.0, TAU), u(1.8, 3.5));
        let (far, peak) = (sigma * u(0.8, 1.8), u(20.0, 100.0));
        for (l, side) in [(l, side), (l + PAIR, -side)] {
            dish.drag[0][l] *= grip;
            dish.drag[1][l] *= slip;
            heading[l] = ahead;
            if !bare(l) {
                start[l] = far;
                let b = &mut dish.salt[0];
                b.x[l] = far * (ahead + side).cos();
                b.y[l] = far * (ahead + side).sin();
                b.peak[l] = peak;
                b.tight[l] = 1.0 / (2.0 * sigma * sigma);
            }
        }
    }
    Setup { dish, heading, start, seed }
}

/// Fit of the real crawl to one window, for one worm. Bends are in units of the real one at each joint,
/// so the nose and tail tip count as much as the middle.
#[derive(Clone, Copy)]
pub(crate) struct Fit {
    sum: [f32; JOINTS],
    square: f32,
    cos: [f32; JOINTS],
    sin: [f32; JOINTS],
}

pub(crate) fn angle(k: usize) -> f32 {
    TAU * 2.0 * (k % WINDOW) as f32 / WINDOW as f32
}

/// Sum of squares of the real crawl over a window.
pub(crate) const POWER: f32 = (JOINTS * WINDOW) as f32 / 2.0;
/// Price of a lasting bend to one side.
const KINK: f32 = 5.0;

/// Price of turning this many times a minute, square at first, then even.
fn dizzy(turns: f32) -> f32 {
    turns.hypot(1.0) - 1.0
}

impl Fit {
    pub(crate) fn new() -> Self {
        Self { sum: [0.0; JOINTS], square: 0.0, cos: [0.0; JOINTS], sin: [0.0; JOINTS] }
    }

    pub(crate) fn add(&mut self, k: usize, curvature: &[Lanes; JOINTS], l: usize) {
        let (s, c) = angle(k).sin_cos();
        for j in 0..JOINTS {
            let x = curvature[j][l] / BEND[j];
            self.sum[j] += x;
            self.square += x * x;
            self.cos[j] += x * c;
            self.sin[j] += x * s;
        }
    }

    pub(crate) fn mean(&self, j: usize) -> f32 {
        self.sum[j] / WINDOW as f32
    }

    /// Where in the stride the window best starts, and how much of the real crawl it then holds.
    pub(crate) fn best(&self) -> (f32, f32) {
        let (mut x, mut y) = (0.0, 0.0);
        for j in 0..JOINTS {
            let (s, c) = PHASE[j].sin_cos();
            x += self.cos[j] * c - self.sin[j] * s;
            y += self.cos[j] * s + self.sin[j] * c;
        }
        ((-y).atan2(x), x.hypot(y))
    }

    fn shape(&self) -> f32 {
        let spread = self.square - self.sum.iter().map(|s| s * s).sum::<f32>() / WINDOW as f32;
        (2.0 * self.best().1 - spread) / POWER
    }
}

fn facing(angle: &[Lanes; LINKS], l: usize) -> f32 {
    angle.iter().map(|a| a[l]).sum::<f32>() / LINKS as f32
}

/// Turns a minute per radian turned in a stretch.
const PER_MINUTE: f32 = 60.0 / TAU / (STRETCH as f32 * DT);

/// Turns a minute over a stretch.
fn turns(from: &Lanes, angle: &[Lanes; LINKS]) -> Lanes {
    std::array::from_fn(|l| (facing(angle, l) - from[l]) * PER_MINUTE)
}

/// Price of a squared radian turned wrong in one window of one dish.
fn per_turn(n: f32) -> f32 {
    let full = STEER * WINDOW as f32 * DT;
    WINDOW as f32 / n / (LANES - BARE) as f32 / (full * full)
}

/// Radians a real worm would turn over the coming window.
fn wanted(center: &[Lanes; 2], angle: &[Lanes; LINKS], d: &Dish<LANES, 1>, l: usize) -> Option<f32> {
    let (dx, dy) = (d.salt[0].x[l] - center[0][l], d.salt[0].y[l] - center[1][l]);
    let far = dx.hypot(dy);
    let (s, c) = facing(angle, l).sin_cos();
    (!bare(l) && far > THERE).then(|| STEER * WINDOW as f32 * DT * (c * dy - s * dx) / far)
}

/// Steps scored, a whole number of stretches.
pub(crate) fn scored(steps: usize) -> std::ops::Range<usize> {
    let first = (SETTLE / DT) as usize;
    first..first + (steps - first) / STRETCH * STRETCH
}

pub fn live(b: &Brain, set: &Setup, seconds: f32) -> Score {
    let d = &set.dish;
    let mut w = Worm::new([0.0; LANES], [0.0; LANES], set.heading, d, set.seed);
    let steps = (seconds / DT) as usize;
    let span = scored(steps);
    let n = span.len() as f32;
    let mut fits = [Fit::new(); LANES];
    let mut out = Score::default();
    let mut kink = [[0.0f32; LANES]; JOINTS];
    let late = (LATE * seconds / DT) as usize;
    let mut from = [0.0f32; LANES];
    let mut plan = [(None, 0.0f32); LANES];
    for k in 0..steps {
        w.step(b, d);
        if span.contains(&k) {
            let at = k - span.start;
            if at % WINDOW == 0 {
                plan = std::array::from_fn(|l| (wanted(&w.body.center, &w.body.angle, d, l), facing(&w.body.angle, l)));
            }
            if (at + 1) % WINDOW == 0 {
                for l in 0..LANES {
                    if let (Some(want), was) = plan[l] {
                        out.steer -= (facing(&w.body.angle, l) - was - want).powi(2) * per_turn(n);
                    }
                }
            }
            if at % STRETCH == 0 {
                from = std::array::from_fn(|l| facing(&w.body.angle, l));
            }
            if (at + 1) % STRETCH == 0 {
                let turns = turns(&from, &w.body.angle);
                let share = STRETCH as f32 / n;
                out.straight -= share * (0..LANES).filter(|&l| bare(l)).map(|l| dizzy(turns[l])).sum::<f32>() / BARE as f32;
                out.straight -= share * (0..PAIR).map(|l| dizzy(0.5 * (turns[l] + turns[l + PAIR]))).sum::<f32>() / PAIR as f32;
            }
            for l in 0..LANES {
                fits[l].add(at, &w.body.curvature, l);
                out.speed += w.body.speed[l] / n / LANES as f32;
            }
            if (at + 1) % WINDOW == 0 {
                out.shape += fits.iter().map(Fit::shape).sum::<f32>() * WINDOW as f32 / n / LANES as f32;
                fits = [Fit::new(); LANES];
            }
            for j in 0..JOINTS {
                for l in (0..LANES).filter(|&l| bare(l)) {
                    kink[j][l] += w.body.curvature[j][l] / BEND[j] / n;
                }
            }
        }
        if k >= late {
            for l in (0..LANES).filter(|&l| !bare(l)) {
                let far = (w.body.center[0][l] - d.salt[0].x[l]).hypot(w.body.center[1][l] - d.salt[0].y[l]);
                out.salt += (1.0 - far / set.start[l]).max(-1.0) / ((steps - late) * (LANES - BARE)) as f32;
            }
        }
    }
    out.straight -= KINK * 2.0 * kink.as_flattened().iter().map(|k| k * k).sum::<f32>() / (JOINTS * BARE) as f32;
    out
}

pub fn plate_of(water: bool) -> Dish<LANES, 1> {
    let mut d = Dish::blank();
    let k = if water { WATER } else { AGAR };
    d.drag = [[k.along; LANES], [k.across; LANES]];
    d.wall = PLATE;
    d
}
