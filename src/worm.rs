//! Body, brain and dish in one loop.
use crate::body::{Body, JOINTS, LINK, LINKS, MAX_CURVATURE, joint_stiffness};
use crate::brain::{Brain, DT, Mind, SENSES, Sense};
use crate::dish::Dish;
use crate::lanes::{F, Noise, map};

/// Temperature the worm was raised at.
pub const HOME: f32 = 20.0;
/// Seconds between the gut's own contraction signals.
const GUT_PERIOD: f32 = 45.0;
/// Seconds without food until fully hungry. Sawin et al. 2000 saw starved behavior after 30 minutes.
const STARVE: f32 = 1800.0;
/// Seconds of steady eating to get full again.
const REFILL: f32 = 600.0;
/// Muscle work, nJ/s, that doubles how fast hunger grows. A guess: crawling takes about 3.
const TIRING: f32 = 10.0;

#[derive(Clone)]
pub struct Worm<const L: usize> {
    pub body: Body<L>,
    pub mind: Mind<L>,
    pub senses: [F<L>; SENSES],
    /// Slow running level that salt, smell and temperature are judged against.
    pub used_to: [F<L>; 3],
    pub oxygen_was: F<L>,
    /// Touch from an eyelash: front, back. Set by whoever runs the dish.
    pub poke: [F<L>; 2],
    pub food: F<L>,
    pub eaten: F<L>,
    /// Mechanical work the muscles are doing, nJ/s.
    pub work: F<L>,
    stiffness: [f32; JOINTS],
    /// 0 full, 1 starved.
    pub hunger: F<L>,
    pub time: f32,
    pub(crate) noise: Noise<L>,
}

impl<const L: usize> Worm<L> {
    pub fn new<const P: usize>(x: F<L>, y: F<L>, heading: F<L>, dish: &Dish<L, P>, seed: u32) -> Self {
        let body = Body::new(x, y, heading);
        let used_to = [dish.salt_at(&x, &y), dish.odor_at(&x, &y), dish.warmth_at(&x, &y)];
        Self {
            body,
            mind: Mind::default(),
            senses: [[0.0; L]; SENSES],
            used_to,
            oxygen_was: Dish::<L, P>::oxygen(&dish.food_at(&x, &y)),
            poke: [[0.0; L]; 2],
            food: [0.0; L],
            eaten: [0.0; L],
            work: [0.0; L],
            stiffness: joint_stiffness(),
            hunger: [0.0; L],
            time: 0.0,
            noise: Noise::new(seed),
        }
    }

    /// Pharynx beats per second.
    pub fn pumping(&self) -> F<L> {
        map(|l| 5.0 * self.mind.organ[0][l])
    }

    fn sense<const P: usize>(&mut self, b: &Brain, dish: &Dish<L, P>) {
        let [x, y] = &self.body.head;
        let [tx, ty] = self.body.tail();
        let salt = dish.salt_at(x, y);
        let odor = dish.odor_at(x, y);
        let warmth = dish.warmth_at(x, y);
        self.food = dish.food_at(x, y);
        let bad = dish.repellent_at(x, y);
        let bad_tail = dish.repellent_at(&tx, &ty);
        let under = dish.food_at(&self.body.center[0], &self.body.center[1]);
        let oxygen = Dish::<L, P>::oxygen(&self.food);
        let now = [salt, odor, warmth];
        let s = &mut self.senses;
        let mut set = |k: Sense, f: &dyn Fn(usize) -> f32| {
            for l in 0..L {
                s[k as usize][l] = f(l).clamp(-1.0, 1.0);
            }
        };
        // Salt and smell are judged by relative change, temperature by absolute change.
        let rise = |k: usize, l: usize, floor: f32| (now[k][l] - self.used_to[k][l]) / (self.used_to[k][l] + floor);
        set(Sense::SaltUp, &|l| (10.0 * rise(0, l, 1.0)).max(0.0));
        set(Sense::SaltDown, &|l| (-10.0 * rise(0, l, 1.0)).max(0.0));
        set(Sense::OdorUp, &|l| (10.0 * rise(1, l, 0.01)).max(0.0));
        set(Sense::OdorDown, &|l| (-10.0 * rise(1, l, 0.01)).max(0.0));
        set(Sense::FoodSmell, &|l| odor[l]);
        set(Sense::Repellent, &|l| bad[l] + dish.drip[0][l]);
        set(Sense::TailRepellent, &|l| bad_tail[l] + dish.drip[1][l]);
        // AFD only works above the temperature the worm was raised at.
        set(Sense::Warming, &|l| {
            let gate = ((warmth[l] - HOME) + 0.5).clamp(0.0, 1.0);
            gate * 8.0 * (warmth[l] - self.used_to[2][l])
        });
        set(Sense::Oxygen, &|l| (oxygen[l] - 13.0) / 8.0);
        set(Sense::OxygenDrop, &|l| (self.oxygen_was[l] - oxygen[l]).max(0.0) / 4.0);
        let press = |l: usize, r: std::ops::Range<usize>| {
            r.map(|i| self.body.contact[i][l]).fold(0.0f32, f32::max) * 200.0
        };
        set(Sense::Nose, &|l| press(l, 0..2));
        set(Sense::FrontTouch, &|l| self.poke[0][l] + press(l, 2..LINKS / 2));
        set(Sense::BackTouch, &|l| self.poke[1][l] + press(l, LINKS / 2..LINKS));
        set(Sense::Lawn, &|l| under[l]);
        // Eating excites NSM more in a worm that has gone without.
        set(Sense::Swallow, &|l| self.food[l] * self.mind.organ[0][l] * (0.4 + 0.6 * self.hunger[l]));
        set(Sense::Hunger, &|l| self.hunger[l]);
        set(Sense::Fed, &|l| 1.0 - self.hunger[l]);
        set(Sense::Stretch, &|l| self.body.curvature.iter().map(|c| c[l]).sum::<f32>() / 100.0);
        let gut = if self.time % GUT_PERIOD > GUT_PERIOD - 2.0 { 1.0 } else { 0.0 };
        set(Sense::GutClock, &|_| gut);
        for k in 0..3 {
            for l in 0..L {
                self.used_to[k][l] += b.adapt[k] * (now[k][l] - self.used_to[k][l]);
            }
        }
        for l in 0..L {
            self.oxygen_was[l] += DT / 2.0 * (oxygen[l] - self.oxygen_was[l]);
        }
    }

    pub fn step<const P: usize>(&mut self, b: &Brain, dish: &Dish<L, P>) {
        self.sense(b, dish);
        self.mind.step(b, &self.senses, &self.body.curvature, &mut self.noise);
        let before = self.body.curvature;
        let (pull, tension) = self.mind.pull();
        self.body.step(&pull, &tension, &dish.drag, dish.wall, DT);
        self.work = [0.0; L];
        for j in 0..JOINTS {
            let k = self.stiffness[j] * LINK * LINK * MAX_CURVATURE / DT;
            for l in 0..L {
                self.work[l] += (k * pull[j][l] * (self.body.curvature[j][l] - before[j][l])).max(0.0);
            }
        }
        for l in 0..L {
            let bite = self.food[l] * self.mind.organ[0][l];
            self.eaten[l] += DT * 5.0 * bite;
            self.hunger[l] = (self.hunger[l] + DT * ((1.0 - bite) * (1.0 + self.work[l] / TIRING) / STARVE - bite / REFILL)).clamp(0.0, 1.0);
        }
        self.time += DT;
    }
}
