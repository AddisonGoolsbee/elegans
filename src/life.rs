//! A life in 16 dishes: what a genome is scored on. For now only crawling and finding salt. Each
//! other skill comes back once the ones before it hold up.
use crate::body::{AGAR, JOINTS, WATER};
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

/// Dishes with nothing in them. The rest have salt.
pub const BARE: usize = 4;

/// The crawl of 12 wild-type worms filmed off food, as measured by `data/crawl.py`: how far each
/// joint bends per body length, head to tail, and where it is in the stride, in radians.
pub const BEND: [f32; JOINTS] = [
    8.1, 10.6, 10.5, 10.2, 9.8, 8.9, 8.2, 7.8, 7.4, 7.1, 6.6, 6.6, 6.8, 6.9, 6.8, 6.6, 6.4, 6.4, 6.4, 6.2, 6.2, 5.9,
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
const SETTLE: f32 = 4.0;
/// Share of a life after which being near the salt counts.
const LATE: f32 = 0.5;

pub const TERMS: usize = 4;

/// Means over the dishes each applies to.
#[derive(Clone, Copy, Default, Debug)]
pub struct Score {
    /// 1 for exactly the real crawl, 0 for lying still.
    pub shape: f32,
    /// 0 without a lasting bend to one side on a bare plate, negative with one.
    pub straight: f32,
    /// Share of the way to the salt covered, 1 is on top of it.
    pub salt: f32,
    /// Body lengths per second, headward. Not trained on. Real worms made 0.235.
    pub speed: f32,
}

impl Score {
    pub fn total(&self, seeking: f32) -> f32 {
        2.0 * self.shape + self.straight + seeking * 2.0 * self.salt
    }

    pub fn names() -> [&'static str; TERMS] {
        ["shape", "straight", "salt", "speed"]
    }

    pub fn values(&self) -> [f32; TERMS] {
        [self.shape, self.straight, self.salt, self.speed]
    }

    pub fn from_values([shape, straight, salt, speed]: [f32; TERMS]) -> Self {
        Self { shape, straight, salt, speed }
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
    for l in 0..LANES {
        // Plates differ: wetter or drier, softer or firmer.
        let grip = u(-0.5, 0.5).exp();
        dish.drag[0][l] *= grip;
        dish.drag[1][l] *= grip * u(0.75, 1.25);
        heading[l] = u(0.0, TAU);
        if l >= BARE {
            let (away, sigma) = (u(0.0, TAU), u(1.8, 3.5));
            start[l] = sigma * u(0.8, 1.8);
            let b = &mut dish.salt[0];
            b.x[l] = start[l] * away.cos();
            b.y[l] = start[l] * away.sin();
            b.peak[l] = u(20.0, 100.0);
            b.tight[l] = 1.0 / (2.0 * sigma * sigma);
        }
    }
    Setup { dish, heading, start, seed }
}

/// Fit of the real crawl to one window, for one worm.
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
pub(crate) fn power() -> f32 {
    BEND.iter().map(|a| a * a).sum::<f32>() * WINDOW as f32 / 2.0
}

impl Fit {
    pub(crate) fn new() -> Self {
        Self { sum: [0.0; JOINTS], square: 0.0, cos: [0.0; JOINTS], sin: [0.0; JOINTS] }
    }

    pub(crate) fn add(&mut self, k: usize, curvature: &[Lanes; JOINTS], l: usize) {
        let (s, c) = angle(k).sin_cos();
        for j in 0..JOINTS {
            let x = curvature[j][l];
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
            x += BEND[j] * (self.cos[j] * c - self.sin[j] * s);
            y += BEND[j] * (self.cos[j] * s + self.sin[j] * c);
        }
        ((-y).atan2(x), x.hypot(y))
    }

    fn shape(&self) -> f32 {
        let spread = self.square - self.sum.iter().map(|s| s * s).sum::<f32>() / WINDOW as f32;
        (2.0 * self.best().1 - spread) / power()
    }
}

/// Steps scored, a whole number of windows.
pub(crate) fn scored(steps: usize) -> std::ops::Range<usize> {
    let first = (SETTLE / DT) as usize;
    first..first + (steps - first) / WINDOW * WINDOW
}

pub fn live(b: &Brain, set: &Setup, seconds: f32) -> Score {
    let d = &set.dish;
    let mut w = Worm::new([0.0; LANES], [0.0; LANES], set.heading, d, set.seed);
    let steps = (seconds / DT) as usize;
    let span = scored(steps);
    let n = span.len() as f32;
    let mut fits = [Fit::new(); LANES];
    let mut out = Score::default();
    let mut kink = [[0.0f32; BARE]; JOINTS];
    let late = (LATE * seconds / DT) as usize;
    for k in 0..steps {
        w.step(b, d);
        if span.contains(&k) {
            let at = k - span.start;
            for l in 0..LANES {
                fits[l].add(at, &w.body.curvature, l);
                out.speed += w.body.speed[l] / n / LANES as f32;
            }
            if (at + 1) % WINDOW == 0 {
                out.shape += fits.iter().map(Fit::shape).sum::<f32>() * WINDOW as f32 / n / LANES as f32;
                fits = [Fit::new(); LANES];
            }
            for j in 0..JOINTS {
                for l in 0..BARE {
                    kink[j][l] += w.body.curvature[j][l] / n;
                }
            }
        }
        if k >= late {
            for l in BARE..LANES {
                let far = (w.body.center[0][l] - d.salt[0].x[l]).hypot(w.body.center[1][l] - d.salt[0].y[l]);
                out.salt += (1.0 - far / set.start[l]).max(-1.0) / ((steps - late) * (LANES - BARE)) as f32;
            }
        }
    }
    let scale = power() / WINDOW as f32 * BARE as f32;
    out.straight = -kink.as_flattened().iter().map(|k| k * k).sum::<f32>() / scale;
    out
}

pub fn plate_of(water: bool) -> Dish<LANES, 1> {
    let mut d = Dish::blank();
    let k = if water { WATER } else { AGAR };
    d.drag = [[k.along; LANES], [k.across; LANES]];
    d.wall = PLATE;
    d
}
