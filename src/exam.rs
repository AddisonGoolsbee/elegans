//! One exam for a whole worm: what it does in dishes it never trained on, against what real worms do.
//! Results of killing neurons are left out on purpose. Brains are picked by this, and those have to stay
//! a check nobody picked for.
use crate::brain::{Anatomy, Brain, DT, MUTANTS};
use crate::dish::{Blob, Dish, SOAK};
use crate::life::{Fit, KNOWN, LANES, WINDOW, Way, likeness, plate_of};
use crate::worm::Worm;
use crate::rng::Mt;
use rayon::prelude::*;

type Row = [f32; LANES];
type Plate = Dish<LANES, 1>;

pub struct Mark {
    pub skill: &'static str,
    pub name: &'static str,
    pub value: f32,
    /// What earns nothing and what earns everything.
    pub scale: (f32, f32),
}

impl Mark {
    pub fn credit(&self) -> f32 {
        ((self.value - self.scale.0) / (self.scale.1 - self.scale.0)).clamp(0.0, 1.0)
    }
}

pub struct Exam(pub Vec<Mark>);

/// What losing a skill costs on top of the gap itself, and how much a mark may dip by luck.
const LOSS: f32 = 3.0;
const SLACK: f32 = 0.04;

impl Exam {
    /// Each skill's credit: half its mean mark and half its worst, so a part that fails can't hide.
    pub fn skills(&self) -> Vec<(&'static str, f32)> {
        self.0.chunk_by(|a, b| a.skill == b.skill).map(|marks| {
            let credit = marks.iter().map(Mark::credit);
            (marks[0].skill, 0.5 * credit.clone().sum::<f32>() / marks.len() as f32 + 0.5 * credit.fold(1.0, f32::min))
        }).collect()
    }

    /// How far from full marks, where one big gap weighs more than many small ones. Smoother than the grade.
    pub fn shortfall(&self) -> f32 {
        self.shortfall_held(&vec![0.0; self.0.len()])
    }

    /// The same, where each mark under its `floor` costs extra, so one skill can't pay for another.
    pub fn shortfall_held(&self, floor: &[f32]) -> f32 {
        let gap = |(m, f): (&Mark, &f32)| 1.0 - m.credit() + LOSS * (f - SLACK - m.credit()).max(0.0);
        100.0 * (self.0.iter().zip(floor).map(|x| gap(x).powi(2)).sum::<f32>() / self.0.len() as f32).sqrt()
    }

    /// Mean of the skills, in percent.
    pub fn grade(&self) -> f32 {
        let all = self.skills();
        100.0 * all.iter().map(|s| s.1).sum::<f32>() / all.len() as f32
    }
}

/// 16 worms, step by step.
struct Film {
    speed: Vec<Row>,
    angle: Vec<Row>,
    center: Vec<[Row; 2]>,
    head: Vec<[Row; 2]>,
    /// Strongest repellent met by the nose.
    dose: Row,
    /// Each window from `STEADY` on, matched to real crawling and to real backing up.
    fits: [Vec<[Fit; LANES]>; 2],
    /// Mean output of each touch neuron.
    touch: Vec<f32>,
    /// Output of each class in `KNOWN` while crawling ahead and while backing up, summed, and steps of each.
    known: [([f32; KNOWN.len()], f32); 2],
}

fn film(b: &Brain, mut d: Plate, turn: Row, seed: u32, steps: usize, act: &dyn Fn(usize, &mut Plate, &mut [Row; 2])) -> Film {
    let mut w = Worm::new([0.0; LANES], [0.0; LANES], turn, &d, 5000 + seed);
    let cells = b.touch_cells();
    let mut f = Film { speed: vec![], angle: vec![], center: vec![], head: vec![], dose: [0.0; LANES], touch: vec![0.0; cells.len()], fits: [vec![], vec![]], known: [([0.0; KNOWN.len()], 0.0); 2] };
    for k in 0..steps {
        w.poke = [[0.0; LANES]; 2];
        act(k, &mut d, &mut w.poke);
        w.step(b, &d);
        let v = &w.body;
        f.speed.push(v.speed);
        f.angle.push(std::array::from_fn(|l| v.angle.iter().map(|a| a[l]).sum::<f32>() / v.angle.len() as f32));
        f.center.push(v.center);
        f.head.push(v.head);
        let met = d.repellent_at(&v.head[0], &v.head[1]);
        (0..LANES).for_each(|l| f.dose[l] = f.dose[l].max(met[l]));
        if let Some(at) = k.checked_sub(STEADY).filter(|_| steps <= 4000) {
            for (fits, way) in f.fits.iter_mut().zip([Way::Ahead, Way::Back]) {
                if at % WINDOW == 0 {
                    fits.push([Fit::new(way); LANES]);
                }
                let now = fits.last_mut().unwrap();
                (0..LANES).for_each(|l| now[l].add(at, &v.curvature, l));
            }
        }
        for l in 0..LANES {
            let v = w.body.speed[l];
            if k >= 1000 && v.abs() > 0.05 {
                let seen = &mut f.known[(v < 0.0) as usize];
                seen.0.iter_mut().zip(&b.known).for_each(|(s, c)| *s += c.iter().map(|&i| w.mind.fire[i][l]).sum::<f32>() / c.len() as f32);
                seen.1 += 1.0;
            }
        }
        f.touch.iter_mut().zip(&cells).for_each(|(t, &i)| *t += w.mind.fire[i][0] / steps as f32);
    }
    f
}

/// How 16 worms take drop after drop of repellent, soaking in and piling up as on the page.
struct Shower {
    /// Share of the drops after the first that each backed up from before the next, or within 6 s.
    backed: Row,
    /// Repellent at its nose summed over time, per minute.
    dose: Row,
    /// Longest time its nose stayed in, s.
    longest: Row,
    /// How far it ended up from where the first one fell, mm.
    away: Row,
}

/// `gaps` has the steps from each drop to the next, `nose` whether a worm gets that drop 1.2 mm ahead or on its body.
fn shower<const P: usize>(b: &Brain, seed: u32, gaps: [usize; P], nose: impl Fn(usize, usize) -> bool) -> Shower {
    let mut d = Dish::<LANES, P>::blank();
    let mut w = Worm::new([0.0; LANES], [0.0; LANES], [0.0; LANES], &d, 5000 + seed);
    (0..1500 + 45 * (seed as usize % 4)).for_each(|_| w.step(b, &d));
    let from = w.body.center;
    let zero = [0.0; LANES];
    let mut out = Shower { backed: zero, dose: zero, longest: zero, away: zero };
    let (time, mut age, mut inside) = (gaps.iter().sum::<usize>() as f32, [0usize; P], zero);
    for i in 0..P {
        let (head, mid) = (w.body.head, w.body.center);
        for l in 0..LANES {
            let (x, y) = (head[0][l] - mid[0][l], head[1][l] - mid[1][l]);
            let on = if nose(i, l) { 1.2 / x.hypot(y) } else { -1.0 };
            (d.repellent[i].x[l], d.repellent[i].y[l]) = (head[0][l] + on * x, head[1][l] + on * y);
        }
        let mut back = [0; LANES];
        for k in 0..gaps[i] {
            for (r, age) in d.repellent.iter_mut().zip(&mut age).take(i + 1) {
                let wide = 0.49 + 2.0 * SOAK * *age as f32 * DT;
                (r.peak, r.tight) = ([0.49 / wide; LANES], [0.5 / wide; LANES]);
                *age += 1;
            }
            w.step(b, &d);
            let met = d.repellent_at(&w.body.head[0], &w.body.head[1]);
            for l in 0..LANES {
                back[l] += (k < 600 && w.body.speed[l] < -0.05) as u32;
                out.dose[l] += met[l] * 60.0 / time;
                inside[l] = if met[l] > 0.2 { inside[l] + DT } else { 0.0 };
                out.longest[l] = out.longest[l].max(inside[l]);
            }
        }
        if i > 0 {
            (0..LANES).for_each(|l| out.backed[l] += (back[l] > 50) as u8 as f32 / (P - 1) as f32);
        }
    }
    out.away = std::array::from_fn(|l| (w.body.center[0][l] - from[0][l]).hypot(w.body.center[1][l] - from[1][l]));
    out
}

impl Film {
    /// Seconds spent backing up from `from` to `to`.
    fn backing(&self, l: usize, from: usize, to: usize) -> f32 {
        self.speed[from..to].iter().filter(|s| s[l] < -0.05).count() as f32 * DT
    }

    /// Start and end of every time it backed up for over half a second.
    fn reversals(&self, l: usize, from: usize) -> Vec<(usize, usize)> {
        let (mut out, mut start) = (vec![], None);
        for k in from..self.speed.len() {
            match (self.speed[k][l] < 0.0, start) {
                (true, None) => start = Some(k),
                (false, Some(s)) => {
                    if k - s > 50 {
                        out.push((s, k));
                    }
                    start = None;
                }
                _ => {}
            }
        }
        out
    }

    /// Mean heading over the stride that starts at a step.
    fn facing(&self, l: usize, k: usize) -> f32 {
        self.angle[k..k + STRIDE].iter().map(|a| a[l]).sum::<f32>() / STRIDE as f32
    }

    fn mean_speed(&self, l: usize, from: usize, to: usize) -> f32 {
        self.speed[from..to].iter().map(|s| s[l]).sum::<f32>() / (to - from) as f32
    }

    fn far(&self, l: usize, k: usize, x: f32) -> f32 {
        (self.head[k][0][l] - x).hypot(self.head[k][1][l])
    }
}

/// When a worm dropped on a plate, or into repellent at step 1000, has settled into its gait.
const STEADY: usize = 1200;
/// Steps in one stride.
const STRIDE: usize = 182;
const SALT: f32 = 60.0;
const KINDS: usize = 23;

fn salted(x: f32, sigma: f32) -> Plate {
    let mut d = plate_of(false);
    (d.salt[0].x, d.salt[0].peak, d.salt[0].tight) = ([x; LANES], [SALT; LANES], [0.5 / (sigma * sigma); LANES]);
    d
}

fn patch(d: &mut Plate, x: f32, y: Row) {
    (d.repellent[0].x, d.repellent[0].y, d.repellent[0].peak, d.repellent[0].tight) = ([x; LANES], y, [1.0; LANES], [1.0; LANES]);
}

fn mean(v: &[f32]) -> f32 {
    v.iter().sum::<f32>() / v.len().max(1) as f32
}

/// The value a share `q` of the list is under. No values earn the worst mark.
fn at(mut v: Vec<f32>, q: f32, none: f32) -> f32 {
    v.sort_by(f32::total_cmp);
    v.get((v.len() as f32 * q) as usize).copied().unwrap_or(none)
}

fn share(v: impl Iterator<Item = bool>) -> f32 {
    let v: Vec<f32> = v.map(|x| x as u8 as f32).collect();
    mean(&v)
}

/// Every worm of four batches.
fn worms(f: &[Film]) -> impl Iterator<Item = (&Film, usize)> {
    f.iter().flat_map(|f| (0..LANES).map(move |l| (f, l)))
}

/// Brains are picked on paper 0 and reported on others, so luck in the picking doesn't count.
pub fn exam(a: &Anatomy, genes: &[f32], paper: u32) -> Exam {
    let b = &a.compile(genes);
    let film = |b: &Brain, d, turn, seed, steps, act: &dyn Fn(usize, &mut Plate, &mut [Row; 2])| film(b, d, turn, 1000 * paper + seed, steps, act);
    let fan = |wide: f32| -> Row { std::array::from_fn(|l| wide * (l as f32 - 7.5)) };
    let ahead = [0.0; LANES];
    // Staggered, so touches and drops land all over the stride.
    let when = |s: u32| 1500 + 45 * s as usize;
    let drip = |s: u32, strong: f32, long: usize| {
        film(b, plate_of(false), ahead, s, 3400, &move |k, d, _| {
            d.drip[0] = [if (when(s)..when(s) + long).contains(&k) { strong } else { 0.0 }; LANES]
        })
    };
    let poke = |s: u32, side: usize, long: usize| {
        film(b, plate_of(false), ahead, 20 + s, 3000, &move |k, _, p| p[side] = [if (when(s)..when(s) + long).contains(&k) { 1.0 } else { 0.0 }; LANES])
    };
    let fade = |s: u32, rate: f32| {
        film(b, plate_of(false), ahead, 40 + s, 3200, &move |k, d, _| {
            d.salt_base = [30.0 * (-rate * k.saturating_sub(when(s)).min(400) as f32 * DT).exp(); LANES];
        })
    };
    // Repellent dropped on a crawling worm, as on the web page. A twin shows where it will be.
    let soak = |d: Plate, turn, seed, at: usize, nose: bool| {
        let twin = film(b, d.clone(), turn, seed, at + 1, &|_, _, _| {});
        let p = if nose { twin.head[at] } else { twin.center[at] };
        film(b, d, turn, seed, at + 1300, &move |k, d, _| {
            if k == at {
                let r = &mut d.repellent[0];
                (r.x, r.y, r.peak, r.tight) = (p[0], p[1], [1.0; LANES], [1.0; LANES]);
            }
        })
    };
    // A second drop where the first has taken the worm, 12 s later, when nearly nothing of the first reaches it.
    let twice = |seed, at: usize| {
        let put = |r: &mut Blob<LANES>, p: [Row; 2]| (r.x, r.y, r.peak, r.tight) = (p[0], p[1], [1.0; LANES], [1.0; LANES]);
        let one = film(b, plate_of(false), ahead, seed, at + 1, &|_, _, _| {}).center[at];
        let two = film(b, plate_of(false), ahead, seed, at + 1201, &|k, d, _| if k == at { put(&mut d.repellent[0], one) }).center[at + 1200];
        film(b, plate_of(false), ahead, seed, at + 2300, &move |k, d, _| {
            if k == at { put(&mut d.repellent[0], one) }
            if k == at + 1200 { put(&mut d.repellent[0], two) }
        })
    };
    let showers: Vec<Shower> = (0..8).into_par_iter().map(|s| shower(b, 1000 * paper + 190 + s, [1000; 6], |_, _| s < 4)).collect();
    // As someone clicking about would: some on it, some ahead.
    let ahead_of = |s: u32| -> [u32; 12] { let mut r = Mt::new(1000 * paper + 210 + s); std::array::from_fn(|_| r.next_u32()) };
    let fast: Vec<Shower> = (0..8).into_par_iter().map(|s| {
        let at = ahead_of(s);
        // 3 to 8 s apart.
        shower(b, 1000 * paper + 200 + s, at.map(|x| 300 + (x >> 16) as usize % 500), |i, l| at[i] >> l & 1 == 1)
    }).collect();
    let calm: Vec<Shower> = (0..8).into_par_iter().map(|s| {
        let at = ahead_of(s + 8);
        shower(b, 1000 * paper + 220 + s, [1500; 8], |i, l| at[i] >> l & 1 == 1)
    }).collect();
    let (in_front, on_it) = showers.split_at(4);
    // Each next to a worm that makes them all.
    let pace = |g: &[f32], s: u32| { let f = film(&a.compile(g), plate_of(false), ahead, s, 4000, &|_, _, _| {}); mean(&(0..LANES).map(|l| f.mean_speed(l, 1000, 4000)).collect::<Vec<_>>()) };
    let paces: Vec<f32> = (0..16).into_par_iter().map(|i| pace(&MUTANTS.get(i / 4).map_or_else(|| genes.to_vec(), |m| a.without(genes, m)), i as u32 % 4)).collect();
    let paces: Vec<f32> = paces.chunks(4).map(mean).collect();
    let keeps = |m: usize| 1.0 - (paces[m] / paces[3].max(0.01) - 1.0).abs();
    let jobs: Vec<(usize, u32)> = (0..KINDS).flat_map(|t| (0..4).map(move |s| (t, s))).collect();
    let mut films: Vec<(usize, Film)> = jobs
        .into_par_iter()
        .map(|(t, s)| {
            let f = match t {
                0 => film(b, plate_of(false), ahead, s, 4000, &|_, _, _| {}),
                1 => film(b, salted(5.0, 2.5), fan(0.1), 50 + s, 24000, &|_, _, _| {}),
                2 => {
                    let mut d = salted(5.0, 2.5);
                    patch(&mut d, 2.5, [0.0; LANES]);
                    film(b, d, fan(0.1), 60 + s, 24000, &|_, _, _| {})
                }
                3 => film(b, salted(1.95, 1.5), fan(0.2), 70 + s, 24000, &|_, _, _| {}),
                4 => {
                    let mut d = plate_of(false);
                    patch(&mut d, 4.0, fan(0.1));
                    film(b, d, ahead, 80 + s, 6000, &|_, _, _| {})
                }
                5 => drip(s, 0.05, 100),
                6 => drip(s, 0.7, 100),
                7 => film(b, plate_of(false), ahead, 90 + s, 3600, &|k, d, _| {
                    d.drip = [[if k >= 1000 { 0.7 } else { 0.0 }; LANES], [if k >= 2400 { 0.7 } else { 0.0 }; LANES]];
                }),
                8 => fade(s, 0.1),
                9 => poke(s, 0, 50),
                10 => poke(s, 1, 50),
                11 => drip(s, 0.7, 500),
                13 => poke(s, 0, 10),
                14 => film(b, salted(7.0, 2.5), fan(0.4), 110 + s, 24000, &|_, _, _| {}),
                15 => {
                    let mut d = salted(6.0, 2.0);
                    patch(&mut d, 2.5, [0.0; LANES]);
                    film(b, d, fan(0.1), 120 + s, 24000, &|_, _, _| {})
                }
                16 => {
                    let mut d = salted(5.0, 2.5);
                    d.salt_base = [50.0; LANES];
                    film(b, d, fan(0.4), 130 + s, 24000, &|_, _, _| {})
                }
                17 => fade(s + 4, 0.01),
                18 => soak(plate_of(false), ahead, 140 + s, when(s), false),
                19 => soak(salted(5.0, 2.5), fan(0.1), 150 + s, 12000 + when(s), true),
                20 => twice(160 + s, when(s)),
                // Poked on the head every 4 to 7 s while it is at salt.
                21 => film(b, salted(1.95, 1.5), fan(0.2), 170 + s, 24000, &|k, _, p| p[0] = std::array::from_fn(|l| (k >= 6000 && k % (400 + 20 * l) < 50) as u8 as f32)),
                // As a click on the page drops it, 2 to 5 mm from the nose.
                22 => film(b, plate_of(false), ahead, 180 + s, 2600, &move |k, d, _| {
                    if k == when(s) {
                        let r = &mut d.salt[0];
                        (r.x, r.y, r.peak, r.tight) = ([6.5; LANES], fan(0.5), [SALT; LANES], [0.125; LANES]);
                    }
                }),
                _ => {
                    let mut d = salted(5.0, 2.5);
                    d.drag.iter_mut().flatten().for_each(|x| *x *= 4.0);
                    film(b, d, fan(0.1), 100 + s, 24000, &|_, _, _| {})
                }
            };
            (t, f)
        })
        .collect();
    films.sort_by_key(|f| f.0);
    let mut sets: Vec<Vec<Film>> = (0..KINDS).map(|_| vec![]).collect();
    films.into_iter().for_each(|(t, f)| sets[t].push(f));
    let [plain, salt, behind, narrow, edge, weak, strong, held, fades, front, back, long, grippy, brief, distant, hidden, salty, slow, soaked, late_soaked, again, poked, landed] = sets.try_into().ok().unwrap();
    // Windows of steady crawling, and of backing up from repellent that stays.
    let gait = |f: &[Film], way: usize, windows: usize| {
        let seen: Vec<&Fit> = f.iter().flat_map(|f| f.fits[way][..windows].as_flattened()).collect();
        likeness(&seen)
    };
    let (ahead, reverse) = (gait(&plain, 0, 7), gait(&held, 1, 3));

    let every = |f: &[Film], g: &dyn Fn(&Film, usize, usize) -> f32| -> Vec<f32> {
        f.iter().enumerate().flat_map(|(s, f)| (0..LANES).map(move |l| g(f, l, when(s as u32)))).collect()
    };
    let reach = |f: &[Film], x: f32| share(worms(f).map(|(f, l)| (0..f.head.len()).any(|k| f.far(l, k, x) < 0.8)));
    // Still there over the last half minute.
    let late = |f: &Film, l: usize, x: f32| (21000..24000).step_by(20).map(|k| f.far(l, k, x)).sum::<f32>() / 150.0;
    let stays = |f: &[Film], x: f32| share(worms(f).map(|(f, l)| late(f, l, x) < 4.0));
    let retreat: Vec<f32> = worms(&behind).chain(worms(&hidden)).flat_map(|(f, l)| f.reversals(l, 1000)).map(|(s, e)| (e - s) as f32 * DT).collect();
    let turn = |f: &Film, l: usize, w: usize, until: usize| (f.facing(l, until) - f.facing(l, w - STRIDE)).abs().to_degrees();
    let backs = |f: &[Film]| mean(&every(f, &|f, l, w| (f.backing(l, w, w + 600) > 0.5) as u8 as f32));
    let drift = every(&plain, &|f, l, _| (f.facing(l, 3800) - f.facing(l, 1000)).to_degrees() / 28.0);
    let runs: Vec<(&Film, usize, usize, usize)> =
        worms(&narrow).flat_map(|(f, l)| f.reversals(l, 1000).into_iter().map(move |(s, e)| (f, l, s, e))).collect();
    let toward: Vec<f32> = runs
        .iter()
        .filter(|r| r.3 + 100 + STRIDE < r.0.center.len())
        .map(|&(f, l, _, e)| {
            // The turn itself takes about a second.
            let e = e + 100;
            let (p, q) = (&f.center[e], &f.center[e + STRIDE]);
            let x = (q[1][l] - p[1][l]).atan2(q[0][l] - p[0][l]) - (-p[1][l]).atan2(1.95 - p[0][l]);
            x.sin().atan2(x.cos()).abs().to_degrees()
        })
        .collect();
    // Worms of one batch crawl nearly in step, so each batch gets its drop at one point of the stride.
    let worst = strong.iter().enumerate().map(|(s, f)| share((0..LANES).map(|l| f.backing(l, when(s as u32), when(s as u32) + 600) > 0.5))).fold(1.0, f32::min);
    let sharp: Vec<f32> = every(&strong, &|f, l, w| (f.facing(l, w + 800) - f.facing(l, w - STRIDE)).to_degrees());
    let spread = {
        let middle = mean(&sharp);
        (sharp.iter().map(|t| (t - middle).powi(2)).sum::<f32>() / sharp.len() as f32).sqrt()
    };
    let quick: Vec<f32> = every(&back, &|f, l, w| {
        let before = f.mean_speed(l, w - 400, w);
        1.0 + (f.mean_speed(l, w + 50, w + 150) - before) / before.max(0.2)
    });
    let veer = mean(&every(&back, &|f, l, w| (f.facing(l, w + 600) - f.facing(l, w - STRIDE)).to_degrees())).abs();
    // Each kind of backing up counts the same, however long it lasts.
    let fires = [0, 1].map(|way| {
        let kinds = [&strong, &fades, &front, &narrow].map(|films| {
            let steps: f32 = films.iter().map(|f| f.known[way].1).sum::<f32>().max(1.0);
            std::array::from_fn::<f32, { KNOWN.len() }, _>(|c| films.iter().map(|f| f.known[way].0[c]).sum::<f32>() / steps)
        });
        std::array::from_fn::<f32, { KNOWN.len() }, _>(|c| mean(&kinds.map(|k| k[c])))
    });
    // Share of the recorded difference between ahead and reverse, 1 for exact. Overshooting costs as much.
    let alike: [f32; KNOWN.len()] = std::array::from_fn(|c| {
        let real = KNOWN[c].1[0] - KNOWN[c].1[1];
        1.0 - ((fires[0][c] - fires[1][c]) / real - 1.0).abs()
    });
    let again_from = |s: &[Shower]| mean(&s.iter().flat_map(|s| s.backed).collect::<Vec<_>>());
    let dose = |s: &[Shower]| mean(&s.iter().flat_map(|s| s.dose).collect::<Vec<_>>());
    let longest = |s: &[Shower]| mean(&s.iter().flat_map(|s| s.longest).collect::<Vec<_>>());
    let mark = |name, value, nothing, everything| Mark { skill: "", name, value, scale: (nothing, everything) };
    let skills = [
        ("crawl", vec![
            mark("crawl like filmed worms", ahead.0, 0.7, 0.95),
            mark("every joint right", ahead.1, -0.075, -0.005),
            mark("crawl straight, deg/s", mean(&drift).abs(), 3.0, 0.5),
        ]),
        ("back up", vec![
            mark("back up like filmed worms", reverse.0, 0.7, 0.95),
            mark("every joint right in reverse", reverse.1, -0.075, -0.005),
            mark("keep backing up while it lasts", share(worms(&held).map(|(f, l)| f.mean_speed(l, 1700, 2300) < -0.1)), 0.5, 1.0),
        ]),
        ("find salt", vec![
            mark("find salt", reach(&salt, 5.0), 0.5, 1.0),
            mark("find salt behind repellent", reach(&behind, 5.0), 0.3, 1.0),
            mark("the same, a narrow drop", reach(&hidden, 6.0), 0.0, 1.0),
            mark("the same within 2 minutes", share(worms(&behind).map(|(f, l)| (0..12000).any(|k| f.far(l, k, 5.0) < 0.8))), 0.2, 0.9),
            mark("find salt 7 mm away in any direction", reach(&distant, 7.0), 0.3, 1.0),
            mark("stay at salt on a grippy plate", stays(&grippy, 5.0), 0.3, 1.0),
            mark("the same on a salty plate", stays(&salty, 5.0), 0.3, 1.0),
            mark("stay at a narrow drop", share(worms(&narrow).map(|(f, l)| late(f, l, 1.95) < 4.5)), 0.5, 1.0),
            mark("the same, poked again and again", share(worms(&poked).map(|(f, l)| late(f, l, 1.95) < 4.5)), 0.3, 1.0),
            mark("how close it stays, mm", at(worms(&narrow).map(|(f, l)| late(f, l, 1.95)).collect(), 0.5, 9.0), 3.0, 1.2),
            mark("back off from salt that just landed", mean(&every(&landed, &|f, l, w| (f.backing(l, w, w + 500) > 0.3) as u8 as f32)), 0.5, 0.02),
            mark("time backing up at salt, s", at(runs.iter().map(|r| (r.3 - r.2) as f32 * DT).collect(), 0.5, 9.0), 5.0, 1.8),
            // Real ones back up about 4 times a minute on a bare plate.
            mark("times a minute it backs up there", runs.iter().filter(|r| r.2 >= 12000).count() as f32 / (2 * 4 * LANES) as f32, 16.0, 6.0),
            mark("longest, s", at(runs.iter().map(|r| (r.3 - r.2) as f32 * DT).collect(), 0.995, 9.0), 9.0, 5.0),
            // The longest of 689 filmed ones: 6.6.
            mark("longest on the way there, s", at(retreat, 0.99, 20.0), 12.0, 6.6),
            mark("off the salt after it, deg", at(toward, 0.5, 180.0), 100.0, 45.0),
        ]),
        ("flee repellent", vec![
            mark("crawl into a patch", share(worms(&edge).map(|(f, l)| f.dose[l] > 0.5)), 0.2, 0.0),
            mark("back up from a weak drop", backs(&weak), 0.2, 1.0),
            mark("back up from a strong drop", backs(&strong), 0.6, 1.0),
            mark("the same, worst point of the stride", worst, 0.4, 1.0),
            mark("back up when it lands on the whole worm", mean(&every(&soaked, &|f, l, w| (f.backing(l, w, w + 400) > 0.5) as u8 as f32)), 0.2, 1.0),
            mark("turn after that, deg ", at(every(&soaked, &|f, l, w| turn(f, l, w, w + 1000)), 0.5, 0.0), 20.0, 90.0),
            mark("the same after 2 minutes, near salt", mean(&every(&late_soaked, &|f, l, w| (f.backing(l, 12000 + w, 12400 + w) > 0.5) as u8 as f32)), 0.5, 1.0),
            // Real worms tire of it too: at 10 s apart some studies see them react less often, others nearly as often
            // (AAAS 2012 paper 8006, Ardiel et al. 2017).
            mark("back up again from one 12 s later", mean(&every(&again, &|f, l, w| (f.backing(l, w + 1200, w + 1600) > 0.5) as u8 as f32)), 0.2, 0.8),
            mark("five more on its body, 10 s apart", again_from(on_it), 0.2, 0.8),
            mark("five more just ahead of it", again_from(in_front), 0.2, 0.8),
            mark("how far it gets from them, mm", at(showers.iter().flat_map(|s| s.away).collect(), 0.5, 0.0), 0.0, 8.0),
            // A worm that can't taste it just crawls on and meets 42 and 17 a minute, so more is worse than not reacting.
            mark("repellent a minute, drops 3 to 8 s apart", dose(&fast), 65.0, 35.0),
            mark("the same, 15 s apart", dose(&calm), 30.0, 12.0),
            mark("longest stretch in it, s", longest(&fast), 50.0, 20.0),
            mark("the same, 15 s apart ", longest(&calm), 50.0, 12.0),
            mark("turn after it, deg", at(every(&strong, &|f, l, w| turn(f, l, w, w + 800)), 0.5, 0.0), 30.0, 120.0),
            // Filmed reversals mostly lasted 1 to 3 s.
            mark("how long a brief drop sets it back, s", at(every(&strong, &|f, l, w| f.backing(l, w, w + 1000)), 0.5, 9.0), 6.0, 3.0),
            mark("turn over 45 deg after 5 s of it", mean(&every(&long, &|f, l, w| (turn(f, l, w, w + 1300) > 45.0) as u8 as f32)), 0.4, 1.0),
            // Standard deviation of filmed ones: 42 to 69.
            mark("spread of those turns, deg", spread, 5.0, 42.0),
            mark("go ahead with both ends in it", share(worms(&held).map(|(f, l)| f.mean_speed(l, 2900, 3500) > 0.1)), 0.5, 1.0),
        ]),
        ("salt fading", vec![
            mark("back up when salt fades", backs(&fades), 0.3, 1.0),
            mark("the same, fading 1% a second", share(slow.iter().enumerate().flat_map(|(s, f)| (0..LANES).map(move |l| f.backing(l, when(s as u32 + 4), when(s as u32 + 4) + 800) > 0.5))), 0.0, 0.4),
            mark("turn when salt fades, deg", at(every(&fades, &|f, l, w| turn(f, l, w, w + 900)), 0.5, 0.0), 30.0, 140.0),
        ]),
        ("front touch", vec![
            mark("back up when touched in front", backs(&front), 0.3, 1.0),
            mark("the same, touched for 0.1 s", backs(&brief), 0.0, 1.0),
            mark("turn after that, deg", at(every(&front, &|f, l, w| turn(f, l, w, w + 600)), 0.5, 180.0), 120.0, 40.0),
        ]),
        ("tail touch", vec![
            // Real ones: up to 1.22 on average (Liu et al. 2022).
            mark("speed after a touch behind", at(quick, 0.5, 0.0), 1.0, 1.2),
            mark("curving after it, deg", veer, 40.0, 10.0),
        ]),
        ("mutants", vec![
            mark("crawl as fast with no dopamine", keeps(0), 0.0, 0.9),
            mark("the same, no serotonin", keeps(1), 0.0, 0.9),
            mark("the same, neither", keeps(2), 0.0, 0.9),
        ]),
        ("neurons", vec![
            mark("ten kinds fire as recorded", mean(&alike), 0.0, 0.8),
            mark("the worst of them", alike.iter().copied().fold(1.0, f32::min), 0.0, 0.6),
            mark("touch neurons at rest", plain.iter().map(|f| f.touch.iter().copied().fold(0.0, f32::max)).fold(0.0, f32::max), 0.6, 0.15),
        ]),
    ];
    Exam(skills.into_iter().flat_map(|(skill, marks)| marks.into_iter().map(move |m| Mark { skill, ..m })).collect())
}
