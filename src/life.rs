//! A life in 16 dishes: what a genome is scored on. For now crawling, finding salt and getting
//! away from repellent. Each other skill comes back once the ones before it hold up.
use crate::body::{AGAR, JOINTS, LINKS, WATER};
use crate::brain::{Brain, DT, Mind, NEURONS, POOLS};
use crate::dish::{Dish, PLATE, SOAK};
use crate::lanes::{F, release};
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
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Task {
    /// Nothing to find or flee. Salt may land nearby, which real worms crawl on from: it is losing salt that
    /// makes them turn.
    Bare,
    Salt,
    /// Drops of repellent on the nose now and then, or one that stays there.
    Drop,
    /// Repellent that stays on the nose, and reaches the tail after the worm has backed up, or falls on both at once.
    /// Real worms then stop backing up (Hilliard et al. 2002), and only crawling gets them out.
    Tail,
    /// Salt to find with drops on the way. Backing up makes the salt fade, which must not keep the worm
    /// in reverse.
    Both,
    /// No salt to find, but the salt everywhere fades now and then. Real worms then back up and turn
    /// (Pierce-Shimomura et al. 1999), which is what brings them back to salt they have passed.
    Fade,
    /// Touches on the front half now and then. Real worms back up (Chalfie et al. 1985).
    Front,
    /// Touches on the back half while it crawls. Real worms speed up.
    Rear,
    /// Drops of repellent landing on it or just ahead every few seconds, which stay on the plate as on the page.
    Rain,
    /// Salt with a patch of repellent in the way.
    Behind,
}

impl Task {
    /// Whether something in the dish makes the worm back up on cue.
    fn flees(self) -> bool {
        matches!(self, Task::Drop | Task::Tail | Task::Both | Task::Fade | Task::Front | Task::Rain)
    }

    fn seeks(self) -> bool {
        matches!(self, Task::Salt | Task::Both | Task::Behind)
    }
}

/// What a batch of dishes teaches. Later lessons fail without the earlier ones.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[cfg_attr(not(target_arch = "wasm32"), derive(clap::ValueEnum))]
pub enum Lesson {
    /// Crawl forward on a bare plate, backward in repellent that never ends, and forward again once the tail
    /// is in it too. Taught later, nothing on the tail can stop a retreat any more.
    Gaits,
    /// Change between the two as repellent comes and goes.
    Switch,
    /// Find salt too, with drops that last as long as the backing up.
    Hold,
    /// The same with brief drops, fading salt and touches in front, but none on the tail.
    Fore,
    /// The same with touches on the tail. What brains are scored on.
    All,
}

impl Lesson {
    /// Which task each pair of dishes gets. There are more than fit, so batches take turns.
    fn tasks(self, seed: u32) -> [Task; PAIR] {
        use Task::*;
        match self {
            Lesson::Gaits => [Bare, Bare, Bare, Drop, Drop, Drop, Tail, Tail],
            Lesson::Switch => [Bare, Bare, Drop, Drop, Drop, Drop, Tail, Tail],
            Lesson::Hold => [Bare, Salt, Salt, Salt, Drop, Drop, Drop, Tail],
            Lesson::All if seed % 3 == 2 => [Rain, Rain, Rain, Rain, Rain, Behind, Behind, Behind],
            Lesson::Fore | Lesson::All if seed % 2 == 0 => [Bare, Salt, Salt, Fade, Both, Drop, Tail, Tail],
            Lesson::Fore => [Bare, Salt, Salt, Fade, Both, Front, Drop, Drop],
            Lesson::All => [Bare, Salt, Salt, Fade, Both, Front, Rear, Drop],
        }
    }

    /// Windows of backing up a drop should cause.
    fn backs(self) -> usize {
        match self {
            Lesson::Gaits => usize::MAX,
            Lesson::Switch => 2,
            Lesson::Hold | Lesson::Fore | Lesson::All => 1,
        }
    }
}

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
/// The same for 40 reversals longer than 2.5 s by 12 worms. The wave runs tail to head.
pub const BACK_BEND: [f32; JOINTS] = [
    6.5, 7.1, 6.8, 6.4, 6.3, 6.4, 6.6, 6.6, 6.9, 6.9, 7.0, 7.0, 6.9, 6.8, 6.8, 7.1, 7.2, 7.1, 7.3, 7.6, 7.5, 7.6,
    8.4, 6.9,
];
pub const BACK_PHASE: [f32; JOINTS] = [
    -3.31, -3.16, -2.89, -2.8, -2.57, -2.26, -1.84, -1.44, -1.03, -0.73, -0.37, 0.0, 0.37, 0.79, 1.25, 1.62, 1.93,
    2.3, 2.58, 2.86, 3.17, 3.57, 3.94, 4.21,
];
/// Strides per second.
pub const STRIDE: f32 = 0.55;
/// The crawl is compared over two strides at a time, free to start anywhere in the stride.
pub(crate) const WINDOW: usize = (2.0 / STRIDE / DT) as usize;
/// Turning is charged over stretches this long, so an early spin can't make up for later circling.
const STRETCH: usize = 3 * WINDOW;
const SETTLE: f32 = 2.0;
const SETTLE_STEPS: usize = (SETTLE / DT) as usize;
/// Share of a life after which being near the salt counts.
const LATE: f32 = 0.5;
/// Least distance the salt score is a share of, mm, for worms that start at the salt.
const STAYING: f32 = 2.0;

/// Turning rate toward salt straight to one side, rad/s. Real worms' turning follows the sine of the
/// angle to the salt (Iino & Yoshida 2009). The size is a guess, about 8 degrees a second.
const STEER: f32 = 0.14;
/// Closer to the salt than this there is nothing to steer for, mm.
const THERE: f32 = 0.7;

pub const TERMS: usize = 12;

/// Means over the dishes each applies to.
#[derive(Clone, Copy, Default, Debug)]
pub struct Score {
    /// 1 for exactly the real crawl, 0 for lying still.
    pub shape: f32,
    /// 0 for a worm that favors neither side and goes straight on a bare plate, negative otherwise.
    pub straight: f32,
    /// Share of the way to the salt covered, 1 is on top of it. Only where no repellent is in the way, or it
    /// would pay not to turn away from that.
    pub salt: f32,
    /// 0 for turning toward the salt as real worms do, -0.5 for never turning.
    pub steer: f32,
    /// Like `shape`, for the real way of backing up just after a drop of repellent.
    pub back: f32,
    /// 0 when every joint moves like the real one. Grows with the square of each joint's miss, so one
    /// stiff joint can't hide among 24.
    pub joints: f32,
    /// 0 for a sharp turn after backing up as big as real ones, -1 for going on the way it came. Where
    /// salt fades it also loses for ending up far from where it turned back.
    pub turn: f32,
    /// Like `shape`, for a quicker crawl after a touch on the tail.
    pub heed: f32,
    /// 0 when the touch neurons rest in worms nothing touches, as real ones do, -1 or so when they always fire.
    pub quiet: f32,
    /// Minus the repellent at its nose, on average, where it lies on the plate. 0 for staying clear of it.
    pub clean: f32,
    /// Body lengths per second, headward. Not trained on. Real worms made 0.232.
    pub speed: f32,
    /// 0 when the `KNOWN` neurons fire as much each way as recorded ones do, negative otherwise. Only in the
    /// total when asked for.
    pub cells: f32,
}

impl Score {
    pub fn total(&self, seeking: f32) -> f32 {
        8.0 * self.shape + 8.0 * self.joints + 6.0 * self.turn + 6.0 * self.heed + 8.0 * self.quiet + 6.0 * self.clean + 8.0 * self.back + self.straight + seeking * (self.salt + 4.0 * self.steer)
    }

    pub fn names() -> [&'static str; TERMS] {
        ["shape", "straight", "salt", "steer", "back", "joints", "turn", "heed", "quiet", "clean", "speed", "cells"]
    }

    pub fn values(&self) -> [f32; TERMS] {
        [self.shape, self.straight, self.salt, self.steer, self.back, self.joints, self.turn, self.heed, self.quiet, self.clean, self.speed, self.cells]
    }

    pub fn from_values([shape, straight, salt, steer, back, joints, turn, heed, quiet, clean, speed, cells]: [f32; TERMS]) -> Self {
        Self { shape, straight, salt, steer, back, joints, turn, heed, quiet, clean, speed, cells }
    }
}

/// Drops of repellent a plate holds. Later ones replace the oldest.
pub const DROPS: usize = 8;
/// How far ahead of the nose some drops land, mm.
const NEARBY: f32 = 1.2;
/// Closer than this to the repellent in its way, a worm may do as it likes, mm.
const SKIRT: f32 = 1.6;

/// What lingers in a brain from minutes before: tired neurons and slow chemicals. Worms that always start
/// without it stop backing up after a few drops.
#[derive(Clone)]
pub struct Worn {
    tired: Box<[Lanes; NEURONS]>,
    chemical: [Lanes; POOLS.next_power_of_two()],
}

impl Worn {
    pub fn of(m: &Mind<LANES>) -> Self {
        Self { tired: m.tired.clone(), chemical: m.chemical }
    }

    /// The same for the next worms: each pair gets what one worm had, or starts rested.
    pub fn pass(&self, from: [Option<usize>; PAIR]) -> Self {
        let rested = Self::of(&Mind::default());
        let row = |was: &Lanes, rest: &Lanes| std::array::from_fn(|l| from[l % PAIR].map_or(rest[l], |w| was[w]));
        let mut out = rested.clone();
        out.tired.iter_mut().zip(&*self.tired).zip(&*rested.tired).for_each(|((o, w), r)| *o = row(w, r));
        out.chemical.iter_mut().zip(&self.chemical).zip(&rested.chemical).for_each(|((o, w), r)| *o = row(w, r));
        out
    }
}

pub struct Setup {
    pub worn: Option<Worn>,
    pub dish: Dish<LANES, DROPS>,
    pub heading: Lanes,
    pub start: Lanes,
    pub lesson: Lesson,
    /// Steps before the second window that a drop lands, or 0 when it lands with the first.
    lead: [usize; LANES],
    /// How strong each drop of repellent is, how many steps it stays, and which window the first is in.
    drop: [(f32, usize, usize); LANES],
    /// Steps the nose repellent takes to reach full strength.
    rise: Lanes,
    /// How strong repellent is on the tail, and how many windows after the nose it gets there.
    tail: [(f32, usize); LANES],
    /// Windows from one drop, poke or fade to the next.
    gap: [usize; LANES],
    /// Windows repellent stays on the nose for, if it stays and then goes.
    stays: [usize; LANES],
    /// Whether each drop of a rain lands on the nose's side, one bit each.
    ahead: [u32; LANES],
    /// Whether the repellent that falls on all of it stays on the plate, so it has to crawl out through it.
    soaks: [bool; LANES],
    /// Whether repellent falls on all of it at once, as strong on the tail as `tail` says next to the nose.
    soaked: [bool; LANES],
    /// How many times the background salt goes up at once, and the steps when it does.
    jump: [(f32, [usize; 2]); LANES],
    /// Share of the background salt lost each second while it fades.
    fade: Lanes,
    seed: u32,
}

pub fn setup(seed: u32) -> Setup {
    lesson(seed, Lesson::All)
}

pub fn lesson(seed: u32, lesson: Lesson) -> Setup {
    let mut r = Mt::new(seed);
    let mut u = |lo: f32, hi: f32| lo + (hi - lo) * r.uniform() as f32;
    let mut dish = Dish::blank();
    let mut heading = [0.0; LANES];
    let mut start = [1.0; LANES];
    let mut drop = [(0.0, 0, 0); LANES];
    let mut tail = [(0.0, 0); LANES];
    let mut fade = [0.0; LANES];
    let mut jump = [(1.0, [usize::MAX; 2]); LANES];
    let mut rise = [0.0; LANES];
    let mut lead = [0; LANES];
    let mut soaked = [false; LANES];
    let mut soaks = [false; LANES];
    let mut stays = [0; LANES];
    let mut nose = [0; LANES];
    let mut gap = [lesson.backs().saturating_add(AFTER); LANES];
    for l in 0..PAIR {
        // Plates differ: wetter or drier, softer or firmer.
        let grip = u(-1.0, 1.6).exp();
        let slip = grip * u(0.75, 1.25);
        let ahead = u(0.0, TAU);
        let (side, sigma) = (u(0.0, TAU), u(1.0, 3.5));
        let (far, peak) = ((sigma * u(0.8, 2.6)).min(9.0), u(10.0, 100.0));
        let base = u(0.0, 50f32.ln()).exp();
        let drops = (u(0.3, 1.0), u(50.0, 150.0) as usize, u(1.0, 4.0) as usize);
        let late = (u(0.2, 1.0), if matches!(lesson, Lesson::Fore | Lesson::All) { 1 + u(0.0, 2.0) as usize } else { u(0.0, 2.0) as usize });
        let held = u(0.0, 1.0) < 0.5;
        // Real ones are faint. The strong ones are there to learn from first, as with the pokes.
        let rate = u(0.03f32.ln(), 0.6f32.ln()).exp();
        let touch = u(15.0, 80.0) as usize;
        let (slow, climb) = (u(0.0, 1.0) < 0.5, u(50.0, 300.0));
        let strong = drops.0;
        let (poke, early, twin) = (u(20f32.ln(), 450f32.ln()).exp() as usize, u(90.0, 130.0) as usize, u(0.0, 1.0) < 0.25);
        let weak = u(0.03f32.ln(), 0.0).exp();
        let soon = u(2.0, 5.0) as usize;
        let (puddle, ends, stay) = (u(0.0, 1.0) < 0.8, u(0.0, 1.0) < 0.75, u(1.0, 3.0) as usize);
        let (home, near) = (u(0.0, 1.0) < 0.5, u(0.2, 1.5));
        let (wet, soak, behind) = (u(0.0, 1.0) < 0.5, u(100.0, 1100.0) as usize, u(0.5, 1.2));
        let (lands, more) = (u(0.0, 1.0) < 0.7, u(1.2f32.ln(), 8f32.ln()).exp());
        let jumps = [u(400.0, 1700.0), u(1900.0, 3600.0)].map(|k| k as usize);
        let drops = match lesson {
            Lesson::Gaits => (drops.0, usize::MAX, 0),
            Lesson::Switch | Lesson::Hold => (drops.0, DELAY + lesson.backs() * WINDOW, drops.2),
            Lesson::Fore | Lesson::All => (weak, drops.1, drops.2),
        };
        let task = lesson.tasks(seed)[l];
        let (bits, often, across, wide) = (u(0.0, 65536.0) as u32, u(1.0, 5.0) as usize, u(0.35, 0.65), u(0.5, 0.75));
        let whole = matches!(lesson, Lesson::Fore | Lesson::All) && (task == Task::Tail && l == 6 || task == Task::Both && wet);
        for (l, side) in [(l, side), (l + PAIR, -side)] {
            dish.drag[0][l] *= grip;
            dish.drag[1][l] *= slip;
            heading[l] = ahead;
            soaked[l] = whole;
            soaks[l] = whole && puddle;
            if matches!(lesson, Lesson::Fore | Lesson::All) && (whole || matches!(task, Task::Drop | Task::Both | Task::Front)) {
                gap[l] = soon;
            }
            match task {
                _ if whole => (drop[l], tail[l]) = ((weak, soak.min(soon * WINDOW - CLEAR), drops.2), (behind, 0)),
                Task::Drop | Task::Both => {
                    drop[l] = if task == Task::Drop && held { (drops.0, usize::MAX, drops.2) } else { drops };
                    if task == Task::Drop && held && ends && matches!(lesson, Lesson::Fore | Lesson::All) {
                        (drop[l].1, stays[l], gap[l]) = (stay * WINDOW, stay, stay + AFTER);
                        continue;
                    }
                    if task == Task::Drop && !held && twin && matches!(lesson, Lesson::Fore | Lesson::All) {
                        (drop[l], lead[l], gap[l]) = ((strong, drops.1, drops.2), early, soon.max(3));
                        continue;
                    }
                    // Like crawling into a patch.
                    if slow && drops.0 > 0.15 && matches!(lesson, Lesson::Fore | Lesson::All) {
                        rise[l] = climb;
                        drop[l].1 = drop[l].1.saturating_add(climb as usize).min(soon * WINDOW - CLEAR);
                    }
                }
                Task::Rain => (drop[l], nose[l], gap[l]) = ((0.0, 0, drops.2), bits, often),
                Task::Front => drop[l] = (drops.0, touch, drops.2),
                // The same drops that make other worms back up for a window or more, so only the touch
                // tells it to stop.
                Task::Rear => drop[l] = (0.0, poke, drops.2),
                Task::Fade => {
                    drop[l] = (0.0, 0, drops.2);
                    fade[l] = rate;
                    dish.salt_base[l] = base;
                }
                Task::Bare if lands && matches!(lesson, Lesson::Fore | Lesson::All) => {
                    jump[l] = (more, jumps);
                    dish.salt_base[l] = base.min(20.0);
                }
                Task::Tail => (drop[l], tail[l]) = ((drops.0, usize::MAX, drops.2), late),
                _ => {}
            }
            if task.seeks() {
                // Some start at the salt, because the others have little life left to stay there once they find it.
                let far = if home && task == Task::Salt && matches!(lesson, Lesson::Fore | Lesson::All) { near } else { far };
                start[l] = far.max(STAYING);
                let (far, side) = if task == Task::Behind { (far.max(4.0), 0.2 * side) } else { (far, side) };
                start[l] = far.max(STAYING);
                if task == Task::Behind {
                    let r = &mut dish.repellent[0];
                    (r.x[l], r.y[l]) = (across * far * (ahead + side).cos(), across * far * (ahead + side).sin());
                    (r.peak[l], r.tight[l]) = (1.0, 0.5 / (wide * wide));
                }
                let b = &mut dish.salt[0];
                b.x[l] = far * (ahead + side).cos();
                b.y[l] = far * (ahead + side).sin();
                b.peak[l] = peak;
                dish.salt_base[l] = base;
                b.tight[l] = 1.0 / (2.0 * sigma * sigma);
            }
        }
    }
    Setup { worn: None, dish, heading, start, lesson, drop, lead, rise, tail, gap, stays, soaks, soaked, ahead: nose, jump, fade, seed }
}

/// Windows of crawling on after a drop, the first of them to change over.
const AFTER: usize = 3;
/// Steps without repellent before the next drop.
const CLEAR: usize = 250;
/// Steps from a drop to the backing up it should cause.
const DELAY: usize = 50;
/// Steps of fading salt before a worm should back up.
const FADING: usize = 220;
/// Getting this much farther from the salt in a window counts as leaving, mm. Crawling straight away is 0.8.
const LEAVING: f32 = 0.3;
/// Share of the salt around it a worm has to lose in a window before it should turn back. A guess: real worms turn
/// more often as salt falls (Pierce-Shimomura et al. 1999), but not at every dip, or they would never crawl on.
const LOST: f32 = 0.15;

/// Repellent left on a worm some seconds after a drop like the page's fell on it: it backs up, then crawls out.
fn puddle(since: f32) -> f32 {
    let out = 0.23 * (since - 2.5).max(0.0);
    (-out * out / 0.98).exp()
}

/// Where each drop of a rain fell.
pub type Fallen = Vec<(usize, [Lanes; 2])>;

impl Setup {
    /// Lands the drops due at a step next to the worms.
    pub fn rain(&self, k: usize, heads: &[Lanes; 2], center: &[Lanes; 2], fallen: &mut Fallen) {
        let Some(since) = (k + DELAY).checked_sub(SETTLE_STEPS).filter(|s| s % WINDOW == 0) else { return };
        if self.lanes(Task::Rain).next().is_none() {
            return;
        }
        let window = since / WINDOW;
        let mut at = [[f32::INFINITY; LANES]; 2];
        for l in self.lanes(Task::Rain).filter(|&l| window >= self.drop[l].2 && (window - self.drop[l].2) % self.gap[l] == 0) {
            let (x, y) = (heads[0][l] - center[0][l], heads[1][l] - center[1][l]);
            let on = if self.ahead[l] >> ((window - self.drop[l].2) / self.gap[l] % 16) & 1 == 1 { NEARBY / x.hypot(y) } else { -1.0 };
            (at[0][l], at[1][l]) = (heads[0][l] + on * x, heads[1][l] + on * y);
        }
        fallen.push((k, at));
    }

    /// The repellent lying on the plate at a step.
    pub fn puddles(&self, k: usize, fallen: &Fallen, d: &mut Dish<LANES, DROPS>) {
        for l in self.lanes(Task::Rain) {
            let landed = fallen.iter().rev().filter(|(at, p)| *at <= k && p[0][l].is_finite());
            let mut spots = landed.take(DROPS);
            for r in &mut d.repellent {
                let Some((at, p)) = spots.next() else {
                    r.peak[l] = 0.0;
                    continue;
                };
                let wide = 0.49 + 2.0 * SOAK * (k - at) as f32 * DT;
                (r.x[l], r.y[l], r.peak[l], r.tight[l]) = (p[0][l], p[1][l], 0.49 / wide, 0.5 / wide);
            }
        }
    }

    /// Dishes with repellent lying on the plate.
    fn littered(&self) -> impl Iterator<Item = usize> + '_ {
        (0..LANES).filter(|&l| matches!(self.task(l), Task::Rain | Task::Behind))
    }

    fn hatch(&self) -> Worm<LANES> {
        let mut w = Worm::new([0.0; LANES], [0.0; LANES], self.heading, &self.dish, self.seed);
        if let Some(worn) = &self.worn {
            (w.mind.tired, w.mind.chemical) = (worn.tired.clone(), worn.chemical);
        }
        w
    }

    pub fn task(&self, l: usize) -> Task {
        self.lesson.tasks(self.seed)[l % PAIR]
    }

    fn lanes(&self, t: Task) -> impl Iterator<Item = usize> + '_ {
        (0..LANES).filter(move |&l| self.task(l) == t)
    }

    fn untouched(&self) -> impl Iterator<Item = usize> + '_ {
        (0..LANES).filter(|&l| !matches!(self.task(l), Task::Front | Task::Rear))
    }

    /// How many readings of touch neurons the score averages over.
    fn calls(&self, feelers: &[usize], steps: f32) -> f32 {
        (self.untouched().count() * feelers.len()) as f32 * steps
    }

    /// Salt this far from the drop of it.
    fn salt_at(&self, l: usize, far: f32) -> f32 {
        let b = &self.dish.salt[0];
        self.dish.salt_base[l] + b.peak[l] * (-far * far * b.tight[l]).exp()
    }

    /// Dishes with salt to find.
    fn seekers(&self) -> impl Iterator<Item = usize> + '_ {
        (0..LANES).filter(|&l| self.task(l).seeks())
    }

    /// Dishes with that task, at least 1 so it can divide.
    fn count(&self, t: Task) -> f32 {
        self.lanes(t).count().max(1) as f32
    }

    /// Whether repellent falls on all of it at once. Real worms then back up too: a common lab test puts a drop by
    /// the tail that wraps the whole worm within about a second, and counts the ones that back up.
    pub fn soaked(&self, l: usize) -> bool {
        self.soaked[l]
    }

    /// Whether it should back up only briefly, with the turn right after.
    fn darts(&self, l: usize) -> bool {
        let brief = matches!(self.lesson, Lesson::Fore | Lesson::All) && self.drop[l].1 != usize::MAX && self.stays[l] == 0;
        matches!(self.task(l), Task::Fade | Task::Front | Task::Salt | Task::Rain) || self.soaked[l] || brief && matches!(self.task(l), Task::Drop | Task::Both)
    }

    /// Whether any turn will do, and any way out, because more repellent may lie wherever it goes.
    fn bolts(&self, l: usize) -> bool {
        self.task(l) == Task::Rain
    }

    /// How far the turn after backing up falls short of leaving what it met behind, as a share of a sharp turn,
    /// and the slope of its square. Any turn away will do, since real ones vary widely. After a gentle touch real
    /// worms mostly go on the way they were heading. A worm already turning toward its back may finish that way.
    fn off_turn(&self, l: usize, turned: f32) -> (f32, f32) {
        if self.bolts(l) {
            return (0.0, 0.0);
        }
        let want = match self.task(l) {
            Task::Front => 0.0,
            _ if turned > OVER => turned.clamp(AWAY[0], AWAY[1]),
            _ => turned.clamp(-AWAY[1], -AWAY[0]),
        };
        let off = (turned - want) / SHARP;
        (off, 2.0 * off / SHARP)
    }

    /// What the worm should be doing in a window: crawl, back up, or either while it changes over.
    fn cue(&self, l: usize, window: usize) -> Option<Way> {
        let first = self.drop[l].2;
        if !self.task(l).flees() && self.task(l) != Task::Rear || window < first {
            return Some(Way::Ahead);
        }
        if self.task(l) == Task::Tail && !self.soaked[l] {
            return match window - first {
                w if w < self.tail[l].1 => Some(Way::Back),
                w if w == self.tail[l].1 => None,
                _ => Some(Way::Ahead),
            };
        }
        if self.drop[l].1 == usize::MAX {
            return Some(Way::Back);
        }
        if self.darts(l) || self.task(l) == Task::Rear {
            // Backing up and turning share one window, because real reversals mostly last a second or three.
            // Backing up that starts late in one window ends in the next.
            return if (window - first) % self.gap[l] <= (self.lead[l] > 0) as usize { None } else { Some(Way::Ahead) };
        }
        let backs = if self.stays[l] > 0 { self.stays[l] } else { self.lesson.backs() };
        match (window - first) % self.gap[l] {
            w if w < backs => Some(Way::Back),
            // The touch comes just before this window. A worm that ignored it would back up for all of it.
            w if w == backs => None,
            _ => Some(Way::Ahead),
        }
    }

    /// Repellent on the nose and on the tail at a step.
    pub fn drip(&self, k: usize) -> [Lanes; 2] {
        let mut out = [[0.0; LANES]; 2];
        for l in 0..LANES {
            let (strong, long, first) = self.drop[l];
            if self.soaks[l] {
                if let Some(since) = (k + DELAY).checked_sub(SETTLE_STEPS + first * WINDOW) {
                    let since = (since % (self.gap[l] * WINDOW)) as f32 * DT;
                    out = [(0, strong), (1, strong * self.tail[l].0)].map(|(end, s)| {
                        let mut row = out[end];
                        row[l] = s * puddle(since - 4.0 * end as f32);
                        row
                    });
                }
                continue;
            }
            let wait = if self.lead[l] > 0 { WINDOW - self.lead[l] } else { 0 };
            let since = (k + DELAY).checked_sub(SETTLE_STEPS + first * WINDOW + wait);
            let lasts = long == usize::MAX;
            if !matches!(self.task(l), Task::Front | Task::Rear) && (lasts && first == 0 || since.is_some_and(|s| lasts || s % (self.gap[l] * WINDOW) < long)) {
                let since = since.map_or(usize::MAX, |s| if lasts { s } else { s % (self.gap[l] * WINDOW) });
                out[0][l] = strong * (since as f32 / self.rise[l].max(1.0)).min(1.0);
            }
            let (strong, late) = self.tail[l];
            if self.soaked[l] {
                out[1][l] = strong * out[0][l];
            } else if since.is_some_and(|s| s >= late * WINDOW) {
                out[1][l] = strong;
            }
        }
        out
    }

    /// Touches on the front and back half at a step.
    pub fn touch(&self, k: usize) -> [Lanes; 2] {
        let mut out = [[0.0; LANES]; 2];
        for l in 0..LANES {
            let (_, long, first) = self.drop[l];
            let Some(since) = (k + DELAY).checked_sub(SETTLE_STEPS + first * WINDOW) else { continue };
            let since = since % (self.gap[l].min(1000) * WINDOW);
            match self.task(l) {
                Task::Front if since < long => out[0][l] = 1.0,
                Task::Rear if since < long => out[1][l] = 1.0,
                _ => {}
            }
        }
        out
    }

    /// Background salt at a step. It fades for `FADING` until a worm should back up, and returns a window later,
    /// while it should crawl. Returning any sooner teaches worms to back up from rising salt instead.
    pub fn salt(&self, k: usize) -> Lanes {
        std::array::from_fn(|l| {
            let base = self.dish.salt_base[l];
            if self.fade[l] == 0.0 {
                let (more, at) = self.jump[l];
                return base * more.powi(at.iter().filter(|&&at| k >= at).count() as i32);
            }
            let since = (k + FADING).checked_sub(SETTLE_STEPS + self.drop[l].2 * WINDOW);
            let since = since.map_or(usize::MAX, |s| s % (self.gap[l] * WINDOW));
            let lost = if since < FADING + WINDOW { since.min(FADING) } else { (2 * FADING + WINDOW).saturating_sub(since) };
            base * (-self.fade[l] * lost as f32 * DT).exp()
        })
    }
}

/// How much neurons fire ahead and in reverse, as a share of their range: every class in `data/neurons.csv`
/// where the two differ by over 0.15.
pub const KNOWN: [(&str, [f32; 2]); 10] = [
    ("AVB", [0.58, 0.30]),
    ("RIB", [0.61, 0.19]),
    ("RID", [0.47, 0.23]),
    ("SIB", [0.53, 0.29]),
    ("RME", [0.51, 0.29]),
    ("AVA", [0.30, 0.49]),
    ("AVE", [0.23, 0.50]),
    ("AIB", [0.30, 0.58]),
    ("RIM", [0.21, 0.44]),
    ("ASG", [0.24, 0.44]),
];

/// Price of a wrong mean level next to a wrong difference between ahead and reverse. At 0 training jams
/// neurons on for good. At 1 it mends levels and leaves the differences backwards.
const LEVEL: f32 = 0.5;

/// Crawling ahead, then backing up from repellent, from fading salt, from a touch, and unprompted.
const MOVES: usize = 5;

/// What a worm is doing, as far as its neurons should show it.
fn doing(set: &Setup, speed: f32, l: usize) -> Option<usize> {
    if speed.abs() < 0.05 {
        return None;
    }
    Some(match set.task(l) {
        _ if speed > 0.0 => 0,
        Task::Drop | Task::Tail | Task::Both | Task::Rain | Task::Behind => 1,
        Task::Fade => 2,
        Task::Front => 3,
        Task::Bare | Task::Salt | Task::Rear => 4,
    })
}

/// Share of each step in the mean for its way. Short kinds of backing up count for more a step, or the long
/// ones from repellent drown them out.
fn shares(steps: [f32; MOVES]) -> [f32; MOVES] {
    let back: f32 = steps[1..].iter().map(|n| n.sqrt()).sum();
    std::array::from_fn(|m| if steps[m] == 0.0 { 0.0 } else if m == 0 { 1.0 / steps[0] } else { 1.0 / (steps[m].sqrt() * back) })
}

/// Price of a touch neuron's level in a worm nothing touches, and its slope. Far below rest is as wrong as
/// firing: it would drag on every neuron coupled to it.
fn unrest(level: f32) -> (f32, f32) {
    let (loud, low) = ((release(level) - 0.1).max(0.0), (-4.0 - level).max(0.0));
    (loud * loud + 4e-4 * low * low, loud / (1.0 + level.abs()).powi(2) - 8e-4 * low)
}

/// Minus the squared error of each class, from its mean output each way, and its slope by those.
fn cells_off(sum: &[[f64; MOVES]; KNOWN.len()], share: [f32; MOVES]) -> [(f32, [f32; 2]); KNOWN.len()] {
    std::array::from_fn(|c| {
        let mean = |of: std::ops::Range<usize>| of.map(|m| (sum[c][m] * share[m] as f64) as f32).sum::<f32>();
        let (ahead, back) = (mean(0..1) - KNOWN[c].1[0], mean(1..MOVES) - KNOWN[c].1[1]);
        let (gap, level) = (ahead - back, 0.5 * (ahead + back));
        (-gap * gap - LEVEL * level * level, [-2.0 * gap - LEVEL * level, 2.0 * gap - LEVEL * level])
    })
}

/// What each worm is asked to do in each window so far.
#[derive(Default)]
pub struct Asks {
    pub way: Vec<[Option<Way>; LANES]>,
    /// Whether it should turn sharply: it has just backed up, and its tail is clear.
    sharp: Vec<[bool; LANES]>,
    /// Whether its tail was just touched.
    heed: Vec<[bool; LANES]>,
    far: Vec<Lanes>,
}

impl Asks {
    /// Adds the next window, from where the worms are as it starts.
    pub fn next(&mut self, set: &Setup, center: &[Lanes; 2]) {
        let i = self.way.len();
        let b = &set.dish.salt[0];
        self.far.push(std::array::from_fn(|l| (center[0][l] - b.x[l]).hypot(center[1][l] - b.y[l])));
        // A worm leaving the salt may back up and turn, or not, but only for a window. Backing up leaves it too, so
        // without an end it would go on backing up. Of 689 filmed reversals the longest took 6.6 s.
        let leaving = |l: usize, i: usize| i > 0 && self.far[i][l] - self.far[i - 1][l] > LEAVING;
        let free = |l: usize| set.task(l).seeks() && leaving(l, i) && self.way[i - 1][l] == Some(Way::Ahead);
        let lost = |l: usize| set.salt_at(l, self.far[i][l]) < (1.0 - LOST) * set.salt_at(l, self.far[i - 1][l]);
        let rested = |l: usize| i < 2 || self.way[i - 2][l] == Some(Way::Ahead);
        let back = |l: usize| set.task(l) == Task::Salt && free(l) && rested(l) && lost(l);
        let cue: [_; LANES] = std::array::from_fn(|l| set.cue(l, i));
        let back: [_; LANES] = std::array::from_fn(back);
        self.sharp.push(std::array::from_fn(|l| back[l] || cue[l].is_none() && (set.soaked[l] || !matches!(set.task(l), Task::Tail | Task::Rear)) && !(set.lead[l] > 0 && (i - set.drop[l].2) % set.gap[l] == 0)));
        self.heed.push(std::array::from_fn(|l| {
            set.task(l) == Task::Rear && cue[l].is_none()
        }));
        let bad = &set.dish.repellent[0];
        let blocked = |l: usize| set.task(l) == Task::Behind && (center[0][l] - bad.x[l]).hypot(center[1][l] - bad.y[l]) < SKIRT;
        let way = std::array::from_fn(|l| if cue[l] == Some(Way::Ahead) && (back[l] || blocked(l) || matches!(set.task(l), Task::Both | Task::Behind) && free(l)) { None } else { cue[l] });
        self.way.push(way);
    }

    /// Windows that ask for each way of moving, over all dishes, at least 1 so it can divide.
    fn asked(&self) -> [f32; 2] {
        [Way::Ahead, Way::Back].map(|w| self.way.as_flattened().iter().filter(|x| **x == Some(w)).count().max(1) as f32)
    }

    fn heeded(&self) -> f32 {
        self.heed.as_flattened().iter().filter(|x| **x).count().max(1) as f32
    }

    fn turned(&self) -> f32 {
        self.sharp.as_flattened().iter().filter(|x| **x).count().max(1) as f32
    }

    /// Windows that ask a worm and its mirror twin for the same way of moving.
    fn shared(&self, l: usize, way: Way) -> Vec<usize> {
        let twin = (l + PAIR) % LANES;
        (0..self.way.len()).filter(|&i| self.way[i][l] == Some(way) && self.way[i][twin] == Some(way)).collect()
    }

    /// Whether a worm and its twin only crawl forward in a stretch, so any turning they share is a fault.
    fn plain(&self, set: &Setup, l: usize, stretch: usize) -> bool {
        let per = STRETCH / WINDOW;
        let ahead = |l: usize| (stretch * per..(stretch + 1) * per).all(|i| self.way[i][l] == Some(Way::Ahead) || self.heed[i][l]);
        !set.task(l).flees() && ahead(l) && ahead((l + PAIR) % LANES)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Way {
    Ahead,
    Back,
}

impl Way {
    pub(crate) fn real(self) -> (&'static [f32; JOINTS], &'static [f32; JOINTS]) {
        match self {
            Way::Ahead => (&BEND, &PHASE),
            Way::Back => (&BACK_BEND, &BACK_PHASE),
        }
    }
}

/// Fit of the real crawl to one window, for one worm. Bends are in units of the real one at each joint,
/// so the nose and tail tip count as much as the middle.
#[derive(Clone, Copy)]
pub(crate) struct Fit {
    way: Way,
    /// How fast the crawl should be, next to the usual one.
    rhythm: f32,
    sum: [f32; JOINTS],
    square: [f32; JOINTS],
    cos: [f32; JOINTS],
    sin: [f32; JOINTS],
}

/// Real worms sped up by up to 22% on average after a touch on the tail (Liu et al. 2022, figure 2j, 1671 touches).
const DASH: f32 = 1.22;

/// Sum of squares of the real crawl over a window.
pub(crate) const POWER: f32 = (JOINTS * WINDOW) as f32 / 2.0;
/// Price of a lasting bend to one side.
const KINK: f32 = 30.0;
/// Price of backing up in a curve that ignores which side things are on.
const SPIN: f32 = 3.0;

/// Price of turning this many times a minute, square at first, then even.
fn dizzy(turns: f32) -> f32 {
    turns.hypot(1.0) - 1.0
}

impl Fit {
    pub(crate) fn new(way: Way) -> Self {
        Self { way, rhythm: 1.0, sum: [0.0; JOINTS], square: [0.0; JOINTS], cos: [0.0; JOINTS], sin: [0.0; JOINTS] }
    }

    /// For a window of a worm: what it was asked to do, or a quicker crawl after a touch on the tail.
    fn asked(asks: &Asks, i: usize, l: usize) -> Self {
        Self { rhythm: if asks.heed[i][l] { DASH } else { 1.0 }, ..Self::new(asks.way[i][l].unwrap_or(Way::Ahead)) }
    }

    fn angle(&self, k: usize) -> f32 {
        self.rhythm * TAU * 2.0 * (k % WINDOW) as f32 / WINDOW as f32
    }

    pub(crate) fn add(&mut self, k: usize, curvature: &[Lanes; JOINTS], l: usize) {
        let (s, c) = self.angle(k).sin_cos();
        let bend = self.way.real().0;
        for j in 0..JOINTS {
            let x = curvature[j][l] / bend[j];
            self.sum[j] += x;
            self.square[j] += x * x;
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
            let (s, c) = self.way.real().1[j].sin_cos();
            x += self.cos[j] * c - self.sin[j] * s;
            y += self.cos[j] * s + self.sin[j] * c;
        }
        ((-y).atan2(x), x.hypot(y))
    }

    /// How each joint's match changes as the start slides along the stride.
    fn slide(&self, start: f32) -> [f32; JOINTS] {
        std::array::from_fn(|j| {
            let (s, c) = (start + self.way.real().1[j]).sin_cos();
            -self.cos[j] * s - self.sin[j] * c
        })
    }

    /// How far each joint is from the real crawl, 0 for exact and 1 for not bending.
    fn miss(&self) -> [f32; JOINTS] {
        let start = self.best().0;
        std::array::from_fn(|j| {
            let (s, c) = (start + self.way.real().1[j]).sin_cos();
            let spread = self.square[j] - self.sum[j] * self.sum[j] / WINDOW as f32;
            1.0 + (spread - 2.0 * (self.cos[j] * c - self.sin[j] * s)) / (0.5 * WINDOW as f32)
        })
    }

    fn shape(&self) -> f32 {
        let spread = self.square.iter().sum::<f32>() - self.sum.iter().map(|s| s * s).sum::<f32>() / WINDOW as f32;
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

/// Price of turning this much more than wanted, in radians, and its slope. Levels off, because a sharp turn
/// is not bad steering.
fn astray(x: f32) -> (f32, f32) {
    let y = 1.0 + x * x;
    (x * x / y, 2.0 * x / (y * y))
}

/// Price of a squared radian turned wrong in one window of one dish.
fn per_turn(n: f32, set: &Setup) -> f32 {
    let full = STEER * WINDOW as f32 * DT;
    WINDOW as f32 / n / set.seekers().count().max(1) as f32 / (full * full)
}

/// Least and most radians of a turn that leaves what it met behind, 120 to 170 degrees. Filmed worms off
/// food turned 92 to 153 degrees after backing up for 1.5 s or more (medians, 14 turns). Real ones also over-turn past 180 through the
/// belly side (Broekmans et al. 2016).
const AWAY: [f32; 2] = [2.1, 3.0];
/// Falling this far short costs 1, which is what not turning at all does.
const SHARP: f32 = 2.1;
/// Turned this far toward its back, a worm goes on that way. A guess that leaves most turns to the belly.
const OVER: f32 = 0.4;
/// Millimeters a worm may move while it backs up from fading salt and turns. A reversal of 1.2 s, the
/// median of 689 filmed ones, covers about this much.
const ROOM: f32 = 0.4;
/// Price of moving that far, next to not turning at all.
const STAY: f32 = 0.25;

/// Steps a worm should spend backing up after a touch in front or as salt fades, the median of 689 filmed
/// reversals, and how far that should take it, mm. The distance is a guess from how fast ours back up.
const DART: usize = 120;
const DARTED: f32 = 0.2;

/// Price of backing up less than that, and its slopes by where the worm starts, ends and faces at the start.
/// Crawling on costs about 1.4.
fn undarted(from: [f32; 2], to: [f32; 2], facing: f32) -> (f32, [f32; 2], f32) {
    let (s, c) = facing.sin_cos();
    let (x, y) = (to[0] - from[0], to[1] - from[1]);
    let off = ((-(x * c + y * s) - DARTED) / (2.0 * DARTED)).min(0.0);
    let by_back = off / DARTED;
    (off * off, [-c * by_back, -s * by_back], by_back * (x * s - y * c))
}

/// Turns a minute a worm and its mirror twin share over a window, which can't be steering.
fn curl(turned: &Lanes, l: usize) -> f32 {
    0.5 * (turned[l] + turned[(l + PAIR) % LANES]) * 60.0 / TAU / (WINDOW as f32 * DT)
}

/// The bend each joint holds on average while moving one way, as far as mirror twins share it. Also
/// how many pairs move that way at all.
fn kinks(seen: &[[Fit; LANES]], asks: &Asks, way: Way) -> ([Lanes; JOINTS], f32) {
    let mut out = [[0.0; LANES]; JOINTS];
    let mut pairs = 0.0f32;
    for l in 0..PAIR {
        let ours = asks.shared(l, way);
        if ours.is_empty() {
            continue;
        }
        pairs += 1.0;
        for j in 0..JOINTS {
            let mean = ours.iter().map(|&i| seen[i][l].mean(j) + seen[i][l + PAIR].mean(j)).sum::<f32>() * 0.5 / ours.len() as f32;
            (out[j][l], out[j][l + PAIR]) = (mean, mean);
        }
    }
    (out, pairs.max(1.0))
}

/// Each joint's miss, averaged over all windows that ask for one way of moving.
fn misses(seen: &[[Fit; LANES]], asks: &Asks, way: Way) -> [f32; JOINTS] {
    let mut out = [0.0; JOINTS];
    let asked = asks.asked()[way as usize];
    for (i, fits) in seen.iter().enumerate() {
        for l in (0..LANES).filter(|&l| asks.way[i][l] == Some(way)) {
            fits[l].miss().iter().zip(&mut out).for_each(|(m, o)| *o += m / asked);
        }
    }
    out
}

/// Radians a real worm would turn over the coming window.
fn wanted(center: &[Lanes; 2], angle: &[Lanes; LINKS], set: &Setup, l: usize) -> Option<f32> {
    let d = &set.dish;
    let (dx, dy) = (d.salt[0].x[l] - center[0][l], d.salt[0].y[l] - center[1][l]);
    let far = dx.hypot(dy);
    let (s, c) = facing(angle, l).sin_cos();
    (set.task(l).seeks() && far > THERE).then(|| STEER * WINDOW as f32 * DT * (c * dy - s * dx) / far)
}

/// Steps scored, a whole number of stretches.
pub(crate) fn scored(steps: usize) -> std::ops::Range<usize> {
    let first = SETTLE_STEPS;
    first..first + (steps - first) / STRETCH * STRETCH
}

pub fn live(b: &Brain, set: &Setup, seconds: f32) -> Score {
    live_while(b, set, seconds, &mut Done::default())
}

/// What each worm was doing at each step, and where drops fell.
#[derive(Clone, Default)]
pub struct Done {
    doing: Vec<[Option<usize>; LANES]>,
    fallen: Fallen,
}

/// Goes by `done` if there is any, and fills it in if not. Slopes take what a worm was doing as given.
pub fn live_while(b: &Brain, set: &Setup, seconds: f32, done: &mut Done) -> Score {
    let given = !done.doing.is_empty();
    let mut d = set.dish.clone();
    let mut w = set.hatch();
    let steps = (seconds / DT) as usize;
    let span = scored(steps);
    let n = span.len() as f32;
    let mut fits = [Fit::new(Way::Ahead); LANES];
    let mut asks = Asks::default();
    let mut out = Score::default();
    let mut seen = vec![];
    let mut spin = 0.0;
    let late = (LATE * seconds / DT) as usize;
    let mut from = [0.0f32; LANES];
    let mut plan = [(None, 0.0f32); LANES];
    let mut was = [[0.0f32; LANES]; 2];
    let feelers = b.touch_cells();
    let mut noisy = 0.0f64;
    let mut fired = [[0.0f64; MOVES]; KNOWN.len()];
    let mut moved = [0.0f32; MOVES];
    for k in 0..steps {
        d.drip = set.drip(k);
        d.salt_base = set.salt(k);
        w.poke = set.touch(k);
        if !given {
            set.rain(k, &w.body.head, &w.body.center, &mut done.fallen);
        }
        set.puddles(k, &done.fallen, &mut d);
        w.step(b, &d);
        if span.contains(&k) {
            let met = d.repellent_at(&w.body.head[0], &w.body.head[1]);
            out.clean -= set.littered().map(|l| met[l]).sum::<f32>() / n / set.littered().count().max(1) as f32;
            let at = k - span.start;
            let i = at / WINDOW;
            if at % WINDOW == 0 {
                asks.next(set, &w.body.center);
                was = w.body.center;
                plan = std::array::from_fn(|l| ((asks.way[i][l] == Some(Way::Ahead)).then(|| wanted(&w.body.center, &w.body.angle, set, l)).flatten(), facing(&w.body.angle, l)));
                fits = std::array::from_fn(|l| Fit::asked(&asks, i, l));
            }
            if at % WINDOW == DART - 1 {
                for l in (0..LANES).filter(|&l| asks.sharp[i][l] && set.darts(l)) {
                    out.turn -= undarted(was.map(|a| a[l]), w.body.center.map(|a| a[l]), plan[l].1).0;
                }
            }
            if (at + 1) % WINDOW == 0 {
                for l in 0..LANES {
                    if let (Some(want), was) = plan[l] {
                        out.steer -= astray(facing(&w.body.angle, l) - was - want).0 * per_turn(n, set);
                    }
                }
                let turned: Lanes = std::array::from_fn(|l| facing(&w.body.angle, l) - plan[l].1);
                for l in (0..LANES).filter(|&l| asks.sharp[i][l]) {
                    out.turn -= set.off_turn(l, turned[l]).0.powi(2);
                    if set.darts(l) && !set.bolts(l) {
                        let moved: f32 = (0..2).map(|a| (w.body.center[a][l] - was[a][l]).powi(2)).sum();
                        out.turn -= STAY * moved / (ROOM * ROOM);
                    }
                }
                for l in (0..PAIR).filter(|&l| asks.way[i][l] == Some(Way::Back)) {
                    spin += dizzy(curl(&turned, l));
                }
            }
            if at % STRETCH == 0 {
                from = std::array::from_fn(|l| facing(&w.body.angle, l));
            }
            if (at + 1) % STRETCH == 0 {
                let turns = turns(&from, &w.body.angle);
                let share = STRETCH as f32 / n;
                out.straight -= share * set.lanes(Task::Bare).map(|l| dizzy(turns[l])).sum::<f32>() / set.count(Task::Bare);
                out.straight -= share * (0..PAIR).filter(|&l| asks.plain(set, l, at / STRETCH)).map(|l| dizzy(0.5 * (turns[l] + turns[l + PAIR]))).sum::<f32>() / PAIR as f32;
            }
            for &i in &feelers {
                noisy += set.untouched().map(|l| unrest(w.mind.level[i][l]).0 as f64).sum::<f64>();
            }
            if !given {
                done.doing.push(std::array::from_fn(|l| doing(set, w.body.speed[l], l)));
            }
            for l in 0..LANES {
                if let Some(m) = done.doing[at][l] {
                    moved[m] += 1.0;
                    for (sum, cells) in fired.iter_mut().zip(&b.known) {
                        sum[m] += cells.iter().map(|&i| release(w.mind.level[i][l]) as f64).sum::<f64>() / cells.len() as f64;
                    }
                }
                fits[l].add(at, &w.body.curvature, l);
                out.speed += w.body.speed[l] / n / LANES as f32;
            }
            if (at + 1) % WINDOW == 0 {
                for l in 0..LANES {
                    match asks.way[i][l] {
                        Some(Way::Ahead) => {
                            out.shape += fits[l].shape();
                        }
                        Some(Way::Back) => out.back += fits[l].shape(),
                        None => {}
                    }
                }
                out.heed += (0..LANES).filter(|&l| asks.heed[i][l]).map(|l| fits[l].shape()).sum::<f32>();
                seen.push(fits);
            }
        }
        if k >= late {
            for l in set.lanes(Task::Salt) {
                let far = (w.body.center[0][l] - d.salt[0].x[l]).hypot(w.body.center[1][l] - d.salt[0].y[l]);
                out.salt += (1.0 - far / set.start[l]).max(-3.0) / (steps - late) as f32 / set.count(Task::Salt);
            }
        }
    }
    let asked = asks.asked();
    out.shape /= asked[0];
    out.back /= asked[1];
    out.turn /= asks.turned();
    out.heed /= asks.heeded();
    out.cells = cells_off(&fired, shares(moved)).iter().map(|c| c.0).sum();
    out.quiet = -(noisy / set.calls(&feelers, n) as f64) as f32;
    out.straight -= SPIN * spin / (0.5 * asked[1]);
    for way in [Way::Ahead, Way::Back] {
        out.joints -= misses(&seen, &asks, way).iter().map(|m| m * m).sum::<f32>() / JOINTS as f32;
        let (kink, pairs) = kinks(&seen, &asks, way);
        out.straight -= KINK * 2.0 * (0..PAIR).map(|l| kink.iter().map(|k| k[l] * k[l]).sum::<f32>()).sum::<f32>() / JOINTS as f32 / pairs;
    }
    out
}

/// How close windows of crawling are to the filmed worms, 1 for exact, and the worst of it joint by joint,
/// 0 for exact.
pub(crate) fn likeness(seen: &[&Fit]) -> (f32, f32) {
    let n = seen.len() as f32;
    let mut miss = [0.0; JOINTS];
    seen.iter().for_each(|f| miss.iter_mut().zip(f.miss()).for_each(|(o, m)| *o += m / n));
    (seen.iter().map(|f| f.shape()).sum::<f32>() / n, -miss.iter().map(|m| m * m).sum::<f32>() / JOINTS as f32)
}

pub fn plate_of(water: bool) -> Dish<LANES, 1> {
    let mut d = Dish::blank();
    let k = if water { WATER } else { AGAR };
    d.drag = [[k.along; LANES], [k.across; LANES]];
    d.wall = PLATE;
    d
}
