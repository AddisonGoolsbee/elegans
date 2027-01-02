//! Two ways to improve a genome. `evolve` tries pairs of opposite random tweaks and moves toward the
//! ones that did better. `learn` runs lives backwards to get the slope along every gene at once.
use crate::exam::{Mark, exam};
use crate::brain::{Anatomy, MUTANTS};
use crate::life::learn::{Aim, priced, study};
use crate::life::{Lesson, PAIR, Score, TERMS, Worn, lesson, live, setup};
use crate::rng::Mt;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};
use std::path::Path;
use std::time::Duration;

type Sections = BTreeMap<String, Vec<f32>>;

#[derive(Serialize, Deserialize)]
struct Saved {
    /// Files from before wiring 2 don't say.
    #[serde(default)]
    wiring: u32,
    generation: usize,
    genes: Sections,
    history: Vec<(usize, Sections)>,
}

#[derive(Clone)]
pub struct Genome {
    pub generation: usize,
    pub genes: Vec<f32>,
    /// Earlier stages, for replaying the training.
    pub history: Vec<(usize, Vec<f32>)>,
}

impl Genome {
    pub fn start(a: &Anatomy) -> Self {
        Self { generation: 0, genes: a.start.clone(), history: vec![] }
    }

    /// Sections the file lacks, or that changed size, keep their starting values.
    pub fn read(a: &Anatomy, path: &Path) -> Self {
        let s: Saved = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        assert_eq!(s.wiring, a.wiring(), "{} was trained on another wiring", path.display());
        let load = |m: &Sections| {
            let mut g = a.start.clone();
            for (name, r) in a.sections() {
                match m.get(name) {
                    Some(v) if v.len() == r.len() => g[r].copy_from_slice(v),
                    _ => eprintln!("{}: starting fresh on {name}", path.display()),
                }
            }
            g
        };
        Self {
            generation: s.generation,
            genes: load(&s.genes),
            history: s.history.iter().map(|(g, m)| (*g, load(m))).collect(),
        }
    }

    pub fn write(&self, a: &Anatomy, path: &Path) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let save = |g: &[f32]| -> Sections {
            let round = |x: &f32| (x * 1e4).round() / 1e4;
            a.sections().into_iter().map(|(n, r)| (n.to_string(), g[r].iter().map(round).collect())).collect()
        };
        let out = Saved {
            wiring: a.wiring(),
            generation: self.generation,
            genes: save(&self.genes),
            history: self.history.iter().map(|(g, v)| (*g, save(v))).collect(),
        };
        let part = path.with_extension("part");
        std::fs::write(&part, serde_json::to_string(&out).unwrap()).unwrap();
        std::fs::rename(part, path).unwrap();
    }
}

pub struct Plan {
    pub pairs: usize,
    pub gens: usize,
    pub sigma: f32,
    pub rate: f32,
    pub seconds: f32,
    pub seeking: f32,
    pub seed: u32,
}

pub fn examine(a: &Anatomy, genes: &[f32], on: Lesson, seeds: std::ops::Range<u32>, seconds: f32) -> Score {
    let b = a.compile(genes);
    let n = seeds.len() as f32;
    let all: Vec<[f32; TERMS]> = seeds.into_par_iter().map(|s| live(&b, &lesson(s, on), seconds).values()).collect();
    let mut sum = [0.0; TERMS];
    all.iter().for_each(|v| (0..TERMS).for_each(|i| sum[i] += v[i] / n));
    Score::from_values(sum)
}

/// Share of its running slope a gene keeps each step.
const MEMORY: f32 = 0.98;
/// A gene only moves as far as its slope stands out from this many times what luck would give. Without that most of
/// every step is luck, and a trained brain wanders off: `examples/stray.rs` measures it.
const DOUBT: f32 = 2.0;
/// Papers of the exam brains are picked on, and grades without a new best before training goes back to the best.
const PICKED_ON: [u32; 2] = [0, 3];
const PATIENCE: usize = 15;

/// A score this far under the best means the brain has tipped over, and training goes back.
const FALL: f32 = 2.5;
/// How far behavior may slip from its best while neurons are taught to fire as recorded: they get full steps down to
/// the first and none past the second, so the crawl has time to find a new way around them.
const SLIP: [f32; 2] = [0.5, 2.5];
/// How far off the neurons are when teaching them starts to ease.
const NEAR: f32 = 0.15;
/// What neurons firing as recorded is worth next to behavior, when judging how far training has come.
const WORTH: f32 = 3.0;
/// The brain kept is a running average of the ones training steps through, which rides out its jumps.
const BLEND: f32 = 0.005;

/// Share of worms that start a life rested. The others carry on from one before, about 3 lives back on average.
const RESTED: f64 = 0.25;

/// Adam, with a rate that falls along a cosine, that leaves genes alone while it can't tell which way is better.
struct Climb {
    mean: Vec<f32>,
    square: Vec<f32>,
    rate: f32,
    gens: usize,
    limits: Vec<[f32; 2]>,
}

impl Climb {
    fn new(a: &Anatomy, rate: f32, gens: usize) -> Self {
        let n = a.at.len;
        Self { mean: vec![0.0; n], square: vec![0.0; n], rate, gens, limits: a.limits() }
    }

    /// `slope` is along each gene measured in units of its scale. `seen` counts the slopes behind the
    /// running means.
    fn step(&mut self, a: &Anatomy, genes: &mut [f32], slope: &[f32], g: usize, seen: usize) {
        let left = 1.0 - g as f32 / self.gens as f32;
        let rate = self.rate * (0.1 + 0.9 * (0.5 - 0.5 * (std::f32::consts::PI * left).cos()));
        for i in 0..genes.len() {
            let (m, v) = (&mut self.mean[i], &mut self.square[i]);
            *m += (1.0 - MEMORY) * (slope[i] - *m);
            *v += 0.1 * (1.0 - MEMORY) * (slope[i] * slope[i] - *v);
            let old = |keep: f32| 1.0 - keep.powi(seen as i32);
            let (mh, vh) = (*m / old(MEMORY), *v / old(1.0 - 0.1 * (1.0 - MEMORY)));
            let sure = mh / (vh.sqrt() + 1e-6);
            // What a slope of pure noise would still average to over the steps it remembers.
            let luck = ((1.0 - MEMORY) / (1.0 + MEMORY) * (2.0 - old(MEMORY)) / old(MEMORY)).sqrt();
            genes[i] += rate * a.scale[i] * sure.signum() * (sure.abs() - DOUBT * luck).max(0.0);
            genes[i] = genes[i].clamp(self.limits[i][0], self.limits[i][1]);
        }
    }
}

fn score(a: &Anatomy, genes: &[f32], on: Lesson, seconds: f32) -> Score {
    examine(a, genes, on, 1_000_000..1_000_016, seconds)
}

/// Saves the brain and returns its score.
fn report(a: &Anatomy, from: &mut Genome, on: Lesson, seconds: f32, clock: std::time::Instant, out: &Path) -> Score {
    let s = score(a, &from.genes, on, seconds);
    let parts: Vec<String> = Score::names().iter().zip(s.values()).map(|(n, v)| format!("{n} {v:.2}")).collect();
    println!(
        "gen {:4}  {:5.0}s  total {:.2}  {}",
        from.generation,
        clock.elapsed().as_secs_f32(),
        s.total(1.0),
        parts.join("  ")
    );
    if from.generation >= from.history.last().map_or(0, |h| h.0 + h.0 / 4 + 20) {
        from.history.push((from.generation, from.genes.clone()));
    }
    from.write(a, out);
    s
}

pub fn evolve(a: &Anatomy, mut from: Genome, plan: &Plan, out: &Path) -> Genome {
    let n = a.at.len;
    let mut climb = Climb::new(a, plan.rate, plan.gens);
    let mut rng = Mt::new(plan.seed);
    let clock = std::time::Instant::now();
    for g in 1..=plan.gens {
        let seeds: Vec<(u32, u32)> = (0..plan.pairs).map(|_| (rng.next_u32(), rng.next_u32())).collect();
        let tried: Vec<(Vec<f32>, f32, f32)> = seeds
            .par_iter()
            .map(|&(tweak, world)| {
                let mut r = Mt::new(tweak);
                let e: Vec<f32> = (0..n).map(|_| r.normal() as f32).collect();
                let set = setup(world);
                let go = |sign: f32| {
                    let genes: Vec<f32> =
                        (0..n).map(|i| from.genes[i] + sign * plan.sigma * a.scale[i] * e[i]).collect();
                    live(&a.compile(&genes), &set, plan.seconds).total(plan.seeking)
                };
                let (up, down) = (go(1.0), go(-1.0));
                (e, up, down)
            })
            .collect();
        let spread = (tried.iter().map(|t| (t.1 - t.2).powi(2)).sum::<f32>() / plan.pairs as f32).sqrt().max(1e-6);
        let mut slope = vec![0.0f32; n];
        for (e, up, down) in &tried {
            let w = ((up - down) / spread).clamp(-2.5, 2.5) / plan.pairs as f32;
            (0..n).for_each(|i| slope[i] += w * e[i]);
        }
        climb.step(a, &mut from.genes, &slope, g, g);
        from.generation += 1;
        if g % 20 == 0 || g == plan.gens {
            report(a, &mut from, Lesson::All, plan.seconds, clock, out);
        }
    }
    from
}

pub struct Course {
    /// Batches of dishes per step.
    pub dishes: usize,
    pub gens: usize,
    pub rate: f32,
    pub seconds: f32,
    /// How much of a slope survives each 10 ms on its way back in time.
    pub keep: f32,
    /// Longest slope one worm may add.
    pub clip: f32,
    /// Random shift of every gene, in units of its scale, different for every batch of dishes.
    pub shake: f32,
    /// Weight of finding salt next to crawling well.
    pub seeking: f32,
    /// Prices of single parts of the score, in place of the usual ones. `examples/climbs.rs` shows which mixes
    /// make which parts better: the slopes of `salt` itself make worms worse at finding it.
    pub worth: String,
    /// How fast to teach neurons to fire as recorded, next to `rate`. They get steps of their own, because
    /// sharing them lets a strong push on neurons shrink the ones that mend the crawl.
    pub cells: f32,
    /// Share of lives lived by worms that can't make some amine.
    pub mutants: f32,
    pub lesson: Lesson,
    pub seed: u32,
}

pub fn learn(a: &Anatomy, mut from: Genome, plan: &Course, out: &Path) -> Genome {
    let n = a.at.len;
    let mut climb = Climb::new(a, plan.rate, plan.gens);
    let mut rng = Mt::new(plan.seed);
    let clock = std::time::Instant::now();
    let aim = Aim { price: priced(plan.seeking, &plan.worth), keep: plan.keep };
    let on_cells = Aim { price: std::array::from_fn(|i| if i == TERMS - 1 { 1.0 } else { 0.0 }), keep: plan.keep };
    let mut climb_cells = Climb::new(a, 0.0, plan.gens);
    let extra = if plan.cells > 0.0 { (plan.dishes / 4).max(1) } else { 0 };
    let mut push = 0.0;
    let worth = |s: &Score| s.total(1.0) + if plan.cells > 0.0 { WORTH * s.cells } else { 0.0 };

    // Grading takes at most a tenth of the time, however busy the computer is.
    let (mut saved, mut took) = (clock.elapsed(), Duration::ZERO);
    let picked = |genes: &[f32]| PICKED_ON.map(|p| exam(a, genes, p).grade()).iter().sum::<f32>() / PICKED_ON.len() as f32;
    let mut best = picked(&from.genes);
    let (mut top, mut since) = (from.genes.clone(), 0);
    let s = score(a, &from.genes, plan.lesson, plan.seconds);
    let mut good = s.total(1.0);
    // The best score so far, and what training goes back to when it falls.
    let mut peak = (worth(&s), from.genes.clone());
    from.write(a, &out.with_extension("best"));
    println!("starts at grade {:.1}, total {:.2}", best, peak.0);
    let mut fresh = 0;
    let mut at = from.genes.clone();
    let mut worn: Vec<Option<Worn>> = vec![None; plan.dishes + extra];
    for g in 1..=plan.gens {
        if plan.cells > 0.0 && g % 20 == 1 {
            let now = score(a, &at, plan.lesson, plan.seconds);
            let slip = good - now.total(1.0);
            // Its steps don't shrink with the slope, so near the goal they would only shake the crawl.
            push = ((SLIP[1] - slip) / (SLIP[1] - SLIP[0])).clamp(0.0, 1.0) * (-now.cells / NEAR).min(1.0);
        }
        let seeds: Vec<u32> = (0..plan.dishes + extra).map(|_| rng.next_u32()).collect();
        let slopes: Vec<Vec<f32>> = seeds
            .par_iter()
            .zip(&mut worn)
            .enumerate()
            .map(|(i, (&s, worn))| {
                // Batches come in twos that are shifted opposite ways.
                let (mut r, way) = (Mt::new(seeds[i - i % 2]), if i % 2 == 0 { plan.shake } else { -plan.shake });
                let shaken: Vec<f32> = at.iter().zip(&a.scale).map(|(x, c)| x + way * c * r.normal() as f32).collect();
                let shaken = if r.uniform() < plan.mutants as f64 { a.without(&shaken, MUTANTS[r.next_u32() as usize % MUTANTS.len()]) } else { shaken };
                // Most worms take over from one that has lived already, in another kind of dish.
                let mut set = lesson(s, plan.lesson);
                set.worn = worn.take().map(|w| {
                    let by = r.next_u32() as usize;
                    w.pass(std::array::from_fn(|l| (r.uniform() > RESTED).then_some((l + by) % PAIR)))
                });
                let (each, tired) = study(a, &shaken, &set, plan.seconds, if i < plan.dishes { &aim } else { &on_cells });
                *worn = Some(tired);
                // Averaged over a dish and its mirror image, a bias to one side gains nothing.
                let both: Vec<[f32; PAIR]> = (0..n)
                    .map(|i| std::array::from_fn(|l| a.scale[i] * (each[i][l] + each[i][l + PAIR])))
                    .collect();
                let part: [f32; PAIR] = std::array::from_fn(|l| {
                    let size = both.iter().map(|v| v[l] * v[l]).sum::<f32>().sqrt();
                    assert!(size.is_finite(), "slope blew up");
                    (plan.clip / size.max(1e-9)).min(1.0)
                });
                both.iter().map(|v| (0..PAIR).map(|l| v[l] * part[l]).sum()).collect()
            })
            .collect();
        let mean = |of: &[Vec<f32>]| -> Vec<f32> { (0..n).map(|i| of.iter().map(|s| s[i]).sum::<f32>() / of.len() as f32).collect() };
        climb.step(a, &mut at, &mean(&slopes[..plan.dishes]), g, g - fresh);
        if extra > 0 {
            climb_cells.rate = climb.rate * plan.cells * push;
            climb_cells.step(a, &mut at, &mean(&slopes[plan.dishes..]), g, g - fresh);
        }
        from.genes.iter_mut().zip(&at).for_each(|(m, x)| *m += BLEND * (x - *m));
        from.generation += 1;
        if clock.elapsed() - saved >= (9 * took).max(Duration::from_secs(45)) || g == plan.gens {
            let began = clock.elapsed();
            let s = report(a, &mut from, plan.lesson, plan.seconds, clock, out);
            good = good.max(s.total(1.0));
            let total = worth(&s);
            let grade = picked(&from.genes);
            saved = clock.elapsed();
            took = saved - began;
            println!("grade {grade:.1}, push on neurons {push:.2}");
            if grade > best {
                (best, since) = (grade, 0);
                top.clone_from(&from.genes);
                from.write(a, &out.with_extension("best"));
            } else {
                since += 1;
            }
            if since == PATIENCE {
                since = 0;
                from.genes.clone_from(&top);
                at.clone_from(&top);
                climb = Climb::new(a, climb.rate, plan.gens);
                climb_cells = Climb::new(a, 0.0, plan.gens);
                fresh = g;
                println!("no better for a while, back to grade {best:.1}");
                continue;
            }
            if total > peak.0 {
                peak = (total, from.genes.clone());
            } else if total < peak.0 - FALL {
                from.genes.clone_from(&peak.1);
                at.clone_from(&peak.1);
                climb = Climb::new(a, 0.5 * climb.rate, plan.gens);
                climb_cells = Climb::new(a, 0.0, plan.gens);
                fresh = g;
                println!("fell too far, back to the best at rate {}", climb.rate);
            }
        }
    }
    from
}

/// Papers `hone` picks on, apart from the ones brains are reported on.
const HONED_ON: [u32; 3] = [10, 11, 12];
/// How many genes a try changes.
const SPREADS: [usize; 4] = [5, 40, 400, usize::MAX];
/// Every so many tries, one that pools what the failed ones showed.
const POOLED: usize = 20;

/// Tries small random changes and keeps the ones that do better on the exam. Slopes can't see a worm decide to
/// turn back or not, and this can. Part of the tries move some genes toward or away from those of `kin`, and no
/// skill of `hold` may be lost.
pub fn hone(a: &Anatomy, mut from: Genome, hold: &[f32], kin: &[Vec<f32>], tries: usize, seed: u32, out: &Path) -> Genome {
    let mut r = Mt::new(seed);
    let limits = a.limits();
    // A nudge too small to matter still moves a paper by 0.3 to 0.6, as tiny differences grow over a long life.
    // So nothing counts on one lucky grade: wins are graded again nudged, and the best worm's grade is a mean of such.
    let nudged = |g: &[f32], r: &mut Mt| -> Vec<f32> {
        (0..a.at.len).map(|i| (g[i] + 1e-5 * a.scale[i] * r.normal() as f32).clamp(limits[i][0], limits[i][1])).collect()
    };
    let held: Vec<Vec<f32>> = (0..4)
        .flat_map(|_| HONED_ON)
        .map(|p| exam(a, &nudged(hold, &mut r), p).0.iter().map(Mark::credit).collect())
        .collect();
    let floor: Vec<f32> = (0..held[0].len()).map(|m| held.iter().map(|h| h[m]).sum::<f32>() / held.len() as f32).collect();
    let grade = |g: &[f32], paper: usize| exam(a, g, HONED_ON[paper]).shortfall_held(&floor);
    let again = |g: &[f32], r: &mut Mt| -> [f32; HONED_ON.len()] {
        let near = nudged(g, r);
        std::array::from_fn(|p| grade(&near, p))
    };
    let mut best = again(&from.genes, &mut r);
    let mut graded = 1.0;
    // Every way of trying has a step size of its own, which grows when it works and shrinks when it doesn't.
    // Never under a fifth of where it began, as steps too small to matter only win by luck.
    const SIZES: [f32; 6] = [0.3, 0.12, 0.05, 0.02, 0.5, 0.02];
    let mut size = SIZES;
    let (mut tried, mut kept) = ([0; 6], [0; 6]);
    // Steps that failed both ways, and how much worse the first way was than the second.
    let mut lost: VecDeque<(Vec<f32>, f32)> = VecDeque::new();
    let clock = std::time::Instant::now();
    println!("starts {best:.2?} short");
    for t in 1..=tries {
        if t % POOLED == 0 {
            let fresh = again(&from.genes, &mut r);
            graded += 1.0;
            best.iter_mut().zip(fresh).for_each(|(b, f)| *b += (f - *b) / graded);
        }
        let way = if t % POOLED == 0 && lost.len() >= POOLED / 2 { 5 } else { r.next_u32() as usize % if kin.is_empty() { 4 } else { 5 } };
        // In units of each gene's scale.
        let step: Vec<f32> = match way {
            5 => {
                // Each failure says how steep it is along its own step, and together they point downhill.
                let mut down = vec![0.0f32; a.at.len];
                for (step, worse) in &lost {
                    let long: f32 = step.iter().map(|x| x * x).sum();
                    down.iter_mut().zip(step).for_each(|(d, x)| *d -= worse.clamp(-2.0, 2.0) * x / long);
                }
                let rms = (down.iter().map(|x| x * x).sum::<f32>() / a.at.len as f32).sqrt();
                down.iter().map(|x| size[5] * x / rms).collect()
            }
            4 => {
                let other = &kin[r.next_u32() as usize % kin.len()];
                let (sign, share) = (if r.uniform() < 0.3 { -1.0 } else { 1.0 }, r.uniform());
                (0..a.at.len).map(|i| if r.uniform() < share { sign * size[4] * (other[i] - from.genes[i]) / a.scale[i] } else { 0.0 }).collect()
            }
            _ => {
                let share = (SPREADS[way] as f64 / a.at.len as f64).min(1.0);
                (0..a.at.len).map(|_| if r.uniform() < share { size[way] * r.normal() as f32 } else { 0.0 }).collect()
            }
        };
        tried[way] += 1;
        let (mut won, mut first) = (false, vec![]);
        // What makes it worse one way often makes it better the other way.
        for sign in if way == 5 { [1.0, 0.3] } else { [1.0, -1.0] } {
            let genes: Vec<f32> = (0..a.at.len).map(|i| (from.genes[i] + sign * step[i] * a.scale[i]).clamp(limits[i][0], limits[i][1])).collect();
            let (mut now, mut worse) = (best, 0.0);
            // Another paper goes first each time, or the failures would all be about one.
            won = (0..HONED_ON.len()).map(|i| (i + t) % HONED_ON.len()).enumerate().all(|(i, p)| {
                now[p] = grade(&genes, p);
                worse += now[p] - best[p];
                if i == 0 {
                    first.push(now[p]);
                }
                worse <= 0.0
            });
            if won {
                now = again(&genes, &mut r);
                won = now.iter().sum::<f32>() < best.iter().sum::<f32>();
            }
            if won {
                (from.genes, best, graded) = (genes, now, 1.0);
                break;
            }
        }
        size[way] = (size[way] * if won { 1.3 } else { 0.95 }).max(0.2 * SIZES[way]);
        if won {
            kept[way] += 1;
            from.generation += 1;
            from.write(a, out);
            println!("try {t:4}  {:5.0}s  {best:.2?} short, {way} by {:.3}", clock.elapsed().as_secs_f32(), size[way]);
        } else if way < 5 {
            lost.push_back((step, first[0] - first[1]));
            if lost.len() > 200 {
                lost.pop_front();
            }
        }
    }
    println!("kept {kept:?} of {tried:?}");
    from
}
