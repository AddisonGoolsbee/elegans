//! What surrounds the worm. Positions in mm, one dish per lane, `P` patches of each kind.
use crate::lanes::{F, exp, map};

/// Radius a 60 mm plate leaves for agar.
pub const PLATE: f32 = 26.0;
/// Spread of a drop as it soaks in, mm^2/s. About that of table salt in water.
pub const SOAK: f32 = 1.5e-3;
/// Air oxygen, and how much a thick lawn uses up, in percent.
const AIR: f32 = 21.0;
const LAWN_OXYGEN: f32 = 8.0;

/// A drop that has diffused into a Gaussian.
#[derive(Clone, Copy)]
pub struct Blob<const L: usize> {
    pub x: F<L>,
    pub y: F<L>,
    pub peak: F<L>,
    /// 1 / (2 sigma^2). A drop `t` seconds old has sigma^2 = 2 D t.
    pub tight: F<L>,
}

impl<const L: usize> Default for Blob<L> {
    fn default() -> Self {
        Self { x: [0.0; L], y: [0.0; L], peak: [0.0; L], tight: [1.0; L] }
    }
}

impl<const L: usize> Blob<L> {
    #[inline(always)]
    fn add(&self, x: &F<L>, y: &F<L>, out: &mut F<L>) {
        for l in 0..L {
            let (dx, dy) = (x[l] - self.x[l], y[l] - self.y[l]);
            out[l] += self.peak[l] * exp(-(dx * dx + dy * dy) * self.tight[l]);
        }
    }
}

/// A round bacterial lawn. It is food, gives off smell, and uses up oxygen.
#[derive(Clone, Copy)]
pub struct Lawn<const L: usize> {
    pub x: F<L>,
    pub y: F<L>,
    pub radius: F<L>,
    pub density: F<L>,
}

impl<const L: usize> Default for Lawn<L> {
    fn default() -> Self {
        Self { x: [0.0; L], y: [0.0; L], radius: [1.0; L], density: [0.0; L] }
    }
}

pub(crate) const EDGE: f32 = 0.15;
/// How far smell drifts before it is lost, mm. A guess. In air it spreads at about 8 mm^2/s (butanone,
/// arXiv 2301.05905), so a lawn's cloud is steady within seconds.
pub(crate) const SMELL_REACH: f32 = 4.0;

impl<const L: usize> Lawn<L> {
    #[inline(always)]
    fn past_edge(&self, x: f32, y: f32, l: usize) -> f32 {
        let (dx, dy) = (x - self.x[l], y - self.y[l]);
        (dx * dx + dy * dy).sqrt() - self.radius[l]
    }
}

#[derive(Clone)]
pub struct Dish<const L: usize, const P: usize> {
    pub salt: [Blob<L>; P],
    /// Even background salt, mM.
    pub salt_base: F<L>,
    pub lawn: [Lawn<L>; P],
    pub repellent: [Blob<L>; P],
    /// Repellent dripped straight onto the nose and onto the tail.
    pub drip: [F<L>; 2],
    /// Degrees C at the center and per mm.
    pub warmth: F<L>,
    pub warmth_slope: [F<L>; 2],
    pub drag: [F<L>; 2],
    pub wall: f32,
}

impl<const L: usize, const P: usize> Dish<L, P> {
    pub fn blank() -> Self {
        Self {
            salt: [Blob::default(); P],
            salt_base: [5.0; L],
            lawn: [Lawn::default(); P],
            repellent: [Blob::default(); P],
            drip: [[0.0; L]; 2],
            warmth: [20.0; L],
            warmth_slope: [[0.0; L]; 2],
            drag: [[crate::body::AGAR.along; L], [crate::body::AGAR.across; L]],
            wall: PLATE,
        }
    }

    pub fn salt_at(&self, x: &F<L>, y: &F<L>) -> F<L> {
        let mut c = self.salt_base;
        self.salt.iter().for_each(|b| b.add(x, y, &mut c));
        c
    }

    pub fn repellent_at(&self, x: &F<L>, y: &F<L>) -> F<L> {
        let mut c = [0.0; L];
        self.repellent.iter().for_each(|b| b.add(x, y, &mut c));
        c
    }

    /// Bacteria underfoot, 0 to 1.
    pub fn food_at(&self, x: &F<L>, y: &F<L>) -> F<L> {
        let mut c = [0.0f32; L];
        for w in &self.lawn {
            for l in 0..L {
                let inside = (0.5 - w.past_edge(x[l], y[l], l) / EDGE).clamp(0.0, 1.0);
                c[l] = c[l].max(inside * w.density[l]);
            }
        }
        c
    }

    pub fn odor_at(&self, x: &F<L>, y: &F<L>) -> F<L> {
        let mut c = [0.0f32; L];
        for w in &self.lawn {
            for l in 0..L {
                let past = w.past_edge(x[l], y[l], l).max(0.0);
                c[l] += w.density[l] * (w.radius[l] / (w.radius[l] + past)).sqrt() * exp(-past / SMELL_REACH);
            }
        }
        c
    }

    pub fn oxygen(food: &F<L>) -> F<L> {
        map(|l| AIR - LAWN_OXYGEN * food[l])
    }

    pub fn warmth_at(&self, x: &F<L>, y: &F<L>) -> F<L> {
        map(|l| self.warmth[l] + self.warmth_slope[0][l] * x[l] + self.warmth_slope[1][l] * y[l])
    }
}
