//! Experiments on a finished worm, set up like the published ones.
use crate::body::{JOINTS, Wave};
use crate::brain::{Anatomy, Brain, DT, NEURONS, Sense};
use crate::lanes::F;
use crate::life::{KNOWN, LANES, Score, live, plate_of, setup};
use crate::dish::Dish;
use crate::worm::Worm;
use rayon::prelude::*;
use serde::Serialize;

#[derive(Clone, Copy, Default, Debug, Serialize)]
pub struct Gait {
    /// mm/s while moving that way, thresholds as in Roberts et al. 2016.
    pub forward: f32,
    pub reverse: f32,
    /// Strides per second.
    pub hz: f32,
    pub forward_share: f32,
    pub reverse_share: f32,
    /// Seconds a forward or reverse bout lasts.
    pub forward_bout: f32,
    pub reverse_bout: f32,
    /// Root mean square curvature, per mm.
    pub bend: f32,
    /// How far muscle runs ahead of the bend it causes, in degrees of a stride.
    pub lead: f32,
    /// Average speed whichever way, mm/s.
    pub pace: f32,
}

const MOVING: f32 = 0.05;
/// Body region compared, away from the freely swinging head and tail.
const TRUNK: std::ops::Range<usize> = 6..18;

/// Running sums for the phase between muscle and bend.
#[derive(Default)]
struct Phase {
    n: f64,
    /// Per joint and lane: muscle, bend, bend^2, rate^2, muscle * bend, muscle * rate.
    sums: Vec<[f64; 6]>,
}

impl Phase {
    fn watch(&mut self, pull: &[F<LANES>; JOINTS], before: &[F<LANES>; JOINTS], now: &[F<LANES>; JOINTS]) {
        self.sums.resize(TRUNK.len() * LANES, [0.0; 6]);
        self.n += 1.0;
        for (a, j) in TRUNK.enumerate() {
            for l in 0..LANES {
                let (m, c, r) = (pull[j][l] as f64, now[j][l] as f64, ((now[j][l] - before[j][l]) / DT) as f64);
                let s = &mut self.sums[a * LANES + l];
                for (k, v) in [m, c, c * c, r * r, m * c, m * r].into_iter().enumerate() {
                    s[k] += v;
                }
            }
        }
    }

    fn lead(&self) -> f32 {
        let (mut x, mut y) = (0.0, 0.0);
        for s in &self.sums {
            let [m, c, cc, rr, mc, mr] = s.map(|v| v / self.n);
            let pace = (rr / (cc - c * c).max(1e-9)).sqrt().max(1e-6);
            x += mc - m * c;
            y += mr / pace;
        }
        y.atan2(x).to_degrees() as f32
    }
}

pub fn gait(b: &Brain, dish: &Dish<LANES, 1>, dead: &[usize], hunger: f32, seconds: f32, batches: u32) -> Gait {
    let runs: Vec<([f32; 11], f32)> = (0..batches)
        .into_par_iter()
        .map(|s| {
            let mut w = Worm::new([0.0; LANES], [0.0; LANES], [0.0; LANES], dish, 9_000 + s);
            dead.iter().for_each(|&i| w.mind.alive[i] = 0.0);
            let mut slow = [0.0f32; LANES];
            let mut lean = [0.0f32; LANES];
            let mut drift = [0.0f32; LANES];
            let mut recent = Wave::<LANES>::new();
            let mut bent = [false; LANES];
            let mut state = [0i32; LANES];
            // forward sum, count, bouts; reverse sum, count, bouts; strides; bend; pace; steps
            let mut t = [0.0f32; 11];
            let mut phase = Phase::default();
            for k in 0..(seconds / DT) as usize {
                w.hunger = [hunger; LANES];
                let before = w.body.curvature;
                w.step(b, dish);
                recent.watch(&before, &w.body.curvature, 1.0 - DT / 1.0);
                if k >= 1000 {
                    phase.watch(&w.mind.pull().0, &before, &w.body.curvature);
                }
                for l in 0..LANES {
                    slow[l] += DT / 0.5 * (w.body.speed[l] - slow[l]);
                    drift[l] += DT / 1.5 * (w.body.speed[l] - drift[l]);
                    let c = w.body.curvature[12][l];
                    lean[l] += DT / 3.0 * (c - lean[l]);
                    if k < 1000 {
                        continue;
                    }
                    if !bent[l] && c - lean[l] > 1.0 {
                        bent[l] = true;
                        t[6] += 1.0;
                    } else if c - lean[l] < -1.0 {
                        bent[l] = false;
                    }
                    let wave = recent.overall(l);
                    let now = if drift[l] > MOVING && wave > 0.0 {
                        1
                    } else if drift[l] < -0.6 * MOVING && wave < -0.3 {
                        -1
                    } else {
                        0
                    };
                    if now != 0 {
                        let o = if now == 1 { 0 } else { 3 };
                        t[o] += drift[l];
                        t[o + 1] += 1.0;
                        if state[l] != now {
                            t[o + 2] += 1.0;
                            state[l] = now;
                        }
                    }
                    t[7] += w.body.curvature.iter().map(|c| c[l] * c[l]).sum::<f32>() / JOINTS as f32;
                    t[8] += slow[l].abs();
                    t[9] += 1.0;
                }
            }
            (t, phase.lead())
        })
        .collect();
    let mut t = [0.0f32; 11];
    runs.iter().for_each(|r| (0..11).for_each(|i| t[i] += r.0[i]));
    let per = |a: f32, b: f32| if b > 0.0 { a / b } else { 0.0 };
    Gait {
        forward: per(t[0], t[1]),
        reverse: per(t[3], t[4]),
        hz: per(t[6], t[9] * DT),
        forward_share: per(t[1], t[9]),
        reverse_share: per(t[4], t[9]),
        forward_bout: per(t[1] * DT, t[2]),
        reverse_bout: per(t[4] * DT, t[5]),
        bend: per(t[7], t[9]).sqrt(),
        lead: runs.iter().map(|r| r.1).sum::<f32>() / runs.len() as f32,
        pace: per(t[8], t[9]),
    }
}

/// Roberts et al. 2016, table 3: stride rate, forward and reverse speed, control then ablated.
/// Never used in training.
pub const ABLATIONS: [(&str, [f32; 2], [f32; 2], [f32; 2]); 5] = [
    ("AVB", [0.355, 0.230], [0.236, 0.109], [0.327, 0.302]),
    ("PVC", [0.283, 0.290], [0.187, 0.192], [0.253, 0.248]),
    ("AVD", [0.270, 0.236], [0.173, 0.141], [0.243, 0.229]),
    ("AVA", [0.302, 0.254], [0.195, 0.155], [0.293, 0.069]),
    ("AVE", [0.264, 0.256], [0.165, 0.160], [0.235, 0.211]),
];

#[derive(Serialize)]
pub struct Ablation {
    pub class: String,
    /// Change from normal in stride rate, forward speed and reverse speed.
    pub simulated: [f32; 3],
    pub real: [f32; 3],
}

#[derive(Serialize)]
pub struct Slowing {
    pub worm: String,
    /// Speed on food over speed off it.
    pub full: f32,
    pub starved: f32,
}

/// A score with and without the sense behind it. No difference means the worm isn't using it.
#[derive(Serialize)]
pub struct Use {
    pub skill: String,
    pub with: f32,
    pub without: f32,
}

#[derive(Serialize)]
pub struct Report {
    pub senses: Vec<Use>,
    pub generation: usize,
    pub normal: Gait,
    pub water: Gait,
    pub ablations: Vec<Ablation>,
    pub slowing: Vec<Slowing>,
}

/// What killing each class does to the crawl, and to backing up from repellent that stays.
pub fn ablations(a: &Anatomy, genes: &[f32]) -> Vec<Ablation> {
    let (b, agar) = (a.compile(genes), plate_of(false));
    let mut foul = plate_of(false);
    foul.drip[0] = [0.7; LANES];
    let both = |dead: &[usize]| [&agar, &foul].map(|d| gait(&b, d, dead, 0.5, 30.0, 4));
    let [normal, fled] = both(&[]);
    let change = |x: f32, y: f32| x.abs() / y.abs().max(1e-6) - 1.0;
    ABLATIONS
        .iter()
        .map(|(class, hz, fwd, rev)| {
            let [g, r] = both(&a.members(class));
            Ablation {
                class: class.to_string(),
                simulated: [change(g.hz, normal.hz), change(g.forward, normal.forward), change(r.reverse, fled.reverse)],
                real: [hz, fwd, rev].map(|v| change(v[1], v[0])),
            }
        })
        .collect()
}

/// Change in crawling speed with every touch neuron killed. Real worms crawl on as before (Chalfie et al. 1985).
pub fn untouching(a: &Anatomy, genes: &[f32]) -> f32 {
    let (b, agar) = (a.compile(genes), plate_of(false));
    let [whole, numb] = [vec![], b.touch_cells()].map(|dead| gait(&b, &agar, &dead, 0.5, 30.0, 4).forward);
    numb / whole - 1.0
}

pub fn report(a: &Anatomy, generation: usize, genes: &[f32]) -> Report {
    let b = a.compile(genes);
    let agar = plate_of(false);
    let normal = gait(&b, &agar, &[], 0.5, 70.0, 8);
    let water = gait(&b, &plate_of(true), &[], 0.5, 70.0, 8);
    let ablations = ablations(a, genes);
    let mut lawn = plate_of(false);
    lawn.lawn[0].radius = [20.0; LANES];
    lawn.lawn[0].density = [0.9; LANES];
    let cells = |cs: &[&str]| cs.iter().flat_map(|c| a.members(c)).collect::<Vec<_>>();
    let slowing = [("Intact", vec![]), ("No dopamine cells", cells(&["CEP", "ADE", "PDE"])), ("No serotonin cells", cells(&["NSM", "ADF", "HSN"]))]
        .into_iter()
        .map(|(worm, dead)| {
            let ratio = |h| gait(&b, &lawn, &dead, h, 50.0, 4).pace / gait(&b, &agar, &dead, h, 50.0, 4).pace.max(1e-6);
            Slowing { worm: worm.to_string(), full: ratio(0.0), starved: ratio(1.0) }
        })
        .collect();
    use Sense::*;
    let trial = |b: &Brain| {
        let all: Vec<_> = (0..24u32).into_par_iter().map(|i| live(b, &setup(3_000_000 + i), 60.0)).collect();
        let n = all.len() as f32;
        move |f: fn(&Score) -> f32| all.iter().map(f).sum::<f32>() / n
    };
    let whole = trial(&b);
    let cases: [(&str, &[Sense], fn(&Score) -> f32); 1] = [("Finding salt", &[SaltUp, SaltDown], |s| s.salt)];
    let senses = cases
        .iter()
        .map(|(skill, cut, f)| Use { skill: skill.to_string(), with: whole(*f), without: trial(&b.numb(cut))(*f) })
        .collect();
    Report { senses, generation, normal, water, ablations, slowing }
}

impl Report {
    pub fn print(&self) {
        let show = |n: &str, g: &Gait| {
            println!(
                "{n:22} {:.2} Hz  fwd {:.3}  rev {:.3} mm/s  time fwd {:2.0}% rev {:2.0}%  bouts {:.1}s / {:.1}s  bend {:.1}/mm",
                g.hz, g.forward, -g.reverse, 100.0 * g.forward_share, 100.0 * g.reverse_share, g.forward_bout,
                g.reverse_bout, g.bend
            )
        };
        show("bare agar", &self.normal);
        println!("{:22} 0.31 Hz  fwd 0.191  rev 0.270 mm/s  time fwd 76% rev 16%  bouts 5.3s / 1.9s", "real (Roberts 2016)");
        show("in water (never seen)", &self.water);
        println!("{:22} about 2 Hz (Boyle 2012)", "real");
        println!("muscle ahead of the bend by {:.0} degrees, real about 45 (Butler 2015)", self.normal.lead);
        println!("\nKilling neurons: change from normal, simulated / real");
        for x in &self.ablations {
            let p = |i: usize| format!("{:+4.0}% / {:+4.0}%", 100.0 * x.simulated[i], 100.0 * x.real[i]);
            println!("{}  stride rate {}   forward {}   reverse {}", x.class, p(0), p(1), p(2));
        }
        println!("\nSkill with the sense and without it");
        for x in &self.senses {
            println!("{:32} {:+.2}  {:+.2}", x.skill, x.with, x.without);
        }
        println!("\nSpeed on food next to off it");
        for x in &self.slowing {
            println!("{:20} full {:.2}  starved {:.2}", x.worm, x.full, x.starved);
        }
    }
}

/// Seconds calcium lags firing by. A guess for the sensor the recorded worms carried.
const LAG: f32 = 1.0;

/// How much more a class fires ahead than backing up, as a share of its range.
pub struct Firing {
    pub class: String,
    pub ours: f32,
    pub real: f32,
    /// Standard error of `real`.
    pub error: f32,
}

/// Every class with recordings in at least 10 real worms (`data/neurons.csv`).
pub fn recorded(a: &Anatomy, genes: &[f32]) -> Vec<Firing> {
    let b = a.compile(genes);
    let runs: Vec<(Vec<f32>, f32)> = (0..8u32).into_par_iter().map(|seed| {
        let set = setup(4_000_000 + seed);
        let mut d = set.dish.clone();
        let mut w = Worm::new([0.0; LANES], [0.0; LANES], set.heading, &d, seed);
        let (mut glow, mut film, mut way) = (vec![[0.0f32; LANES]; NEURONS], vec![], vec![]);
        for k in 0..6000 {
            (d.drip, d.salt_base, w.poke) = (set.drip(k), set.salt(k), set.touch(k));
            w.step(&b, &d);
            for i in 0..NEURONS {
                (0..LANES).for_each(|l| glow[i][l] += DT / LAG * (w.mind.fire[i][l] - glow[i][l]));
            }
            if k >= 500 && k % 60 == 0 {
                film.push(glow.clone());
                way.push(w.body.speed);
            }
        }
        let (mut gap, mut worms) = (vec![0.0f32; NEURONS], 0.0);
        for l in 0..LANES {
            let goes = |s: &[f32; LANES], back: bool| if back { s[l] < -0.02 } else { s[l] > 0.02 };
            let count = |back: bool| way.iter().filter(|s| goes(s, back)).count();
            if count(true) < 5 || count(false) < 5 {
                continue;
            }
            worms += 1.0;
            for i in 0..NEURONS {
                let mut s: Vec<f32> = film.iter().map(|f| f[i][l]).collect();
                s.sort_by(f32::total_cmp);
                let (lo, hi) = (s[s.len() / 50], s[s.len() - 1 - s.len() / 50]);
                let mean = |back: bool| {
                    film.iter().zip(&way).filter(|(_, s)| goes(s, back))
                        .map(|(f, _)| ((f[i][l] - lo) / (hi - lo).max(1e-6)).clamp(0.0, 1.0)).sum::<f32>() / count(back) as f32
                };
                gap[i] += mean(false) - mean(true);
            }
        }
        (gap, worms)
    }).collect();
    let worms: f32 = runs.iter().map(|r| r.1).sum::<f32>().max(1.0);
    include_str!("../data/neurons.csv").lines().skip(1).filter_map(|row| {
        let v: Vec<&str> = row.split(',').collect();
        let n = |i: usize| v[i].parse::<f32>().unwrap();
        a.classes.iter().any(|c| c == v[0]).then(|| {
            let cells = a.members(v[0]);
            let ours = runs.iter().flat_map(|r| cells.iter().map(|&i| r.0[i])).sum::<f32>() / worms / cells.len() as f32;
            Firing { class: v[0].into(), ours, real: n(2) - n(3), error: n(4) / n(1).sqrt() }
        })
    }).collect()
}

/// Correlation of ours with real ones over the classes nobody trained on, how many of those that clearly
/// change go the right way, and how many there are.
pub fn untaught(all: &[Firing]) -> (f32, usize, usize) {
    let rest: Vec<_> = all.iter().filter(|f| KNOWN.iter().all(|k| k.0 != f.class)).collect();
    let mean = |g: &dyn Fn(&Firing) -> f32| rest.iter().map(|f| g(f)).sum::<f32>() / rest.len() as f32;
    let (x, y) = (mean(&|f| f.ours), mean(&|f| f.real));
    let r = mean(&|f| (f.ours - x) * (f.real - y)) / (mean(&|f| (f.ours - x).powi(2)) * mean(&|f| (f.real - y).powi(2))).sqrt();
    let clear: Vec<_> = rest.iter().filter(|f| f.real.abs() > 3.0 * f.error).collect();
    (r, clear.iter().filter(|f| f.ours * f.real > 0.0).count(), clear.len())
}
