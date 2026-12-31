//! Two ways to improve a genome. `evolve` tries pairs of opposite random tweaks and moves toward the
//! ones that did better. `learn` runs lives backwards to get the slope along every gene at once.
use crate::exam::exam;
use crate::brain::Anatomy;
use crate::life::learn::{Aim, prices, study};
use crate::life::{Lesson, PAIR, Score, lesson, TERMS, live, setup};
use crate::rng::Mt;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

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

/// Adam, with a rate that falls along a cosine and a slight pull back to the starting genes.
/// A score this far under the best means the brain has tipped over, and training goes back.
const FALL: f32 = 2.5;
/// The brain kept is a running average of the ones training steps through, which rides out its jumps.
const BLEND: f32 = 0.02;

struct Climb {
    mean: Vec<f32>,
    square: Vec<f32>,
    rate: f32,
    gens: usize,
}

impl Climb {
    fn new(n: usize, rate: f32, gens: usize) -> Self {
        Self { mean: vec![0.0; n], square: vec![0.0; n], rate, gens }
    }

    /// `slope` is along each gene measured in units of its scale. `seen` counts the slopes behind the
    /// running means.
    fn step(&mut self, a: &Anatomy, genes: &mut [f32], slope: &[f32], g: usize, seen: usize) {
        let left = 1.0 - g as f32 / self.gens as f32;
        let rate = self.rate * (0.1 + 0.9 * (0.5 - 0.5 * (std::f32::consts::PI * left).cos()));
        for i in 0..genes.len() {
            let (m, v) = (&mut self.mean[i], &mut self.square[i]);
            *m += 0.1 * (slope[i] - *m);
            *v += 0.01 * (slope[i] * slope[i] - *v);
            let (mh, vh) = (*m / (1.0 - 0.9f32.powi(seen as i32)), *v / (1.0 - 0.99f32.powi(seen as i32)));
            genes[i] += rate * a.scale[i] * mh / (vh.sqrt() + 1e-6);
            genes[i] += 2e-3 * rate * (a.start[i] - genes[i]);
        }
    }
}

fn score(a: &Anatomy, genes: &[f32], on: Lesson, seconds: f32) -> Score {
    examine(a, genes, on, 1_000_000..1_000_016, seconds)
}

/// Saves the brain and returns its score, with `avb` as the weight of AVB.
fn report(a: &Anatomy, from: &mut Genome, on: Lesson, seconds: f32, avb: f32, clock: std::time::Instant, out: &Path) -> f32 {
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
    s.total(1.0) + avb * s.avb
}

pub fn evolve(a: &Anatomy, mut from: Genome, plan: &Plan, out: &Path) -> Genome {
    let n = a.at.len;
    let mut climb = Climb::new(n, plan.rate, plan.gens);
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
            report(a, &mut from, Lesson::All, plan.seconds, 0.0, clock, out);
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
    /// Weight of AVB firing less in reverse.
    pub avb: f32,
    pub lesson: Lesson,
    pub seed: u32,
}

pub fn learn(a: &Anatomy, mut from: Genome, plan: &Course, out: &Path) -> Genome {
    let n = a.at.len;
    let mut climb = Climb::new(n, plan.rate, plan.gens);
    let mut rng = Mt::new(plan.seed);
    let clock = std::time::Instant::now();
    let mut aim = Aim { price: prices(plan.seeking), keep: plan.keep };

    let mut saved = clock.elapsed();
    let mut best = exam(a, &from.genes, 0).grade();
    let s = score(a, &from.genes, plan.lesson, plan.seconds);
    // The best score so far, and what training goes back to when it falls.
    let mut peak = (s.total(1.0) + plan.avb * s.avb, from.genes.clone());
    from.write(a, &out.with_extension("best"));
    println!("starts at grade {:.1}, total {:.2}", best, peak.0);
    let mut fresh = 0;
    let mut at = from.genes.clone();
    for g in 1..=plan.gens {
        // The other skills need time to find a new way around AVB.
        *aim.price.last_mut().unwrap() = plan.avb * (2.0 * g as f32 / plan.gens as f32).min(1.0);
        let seeds: Vec<u32> = (0..plan.dishes).map(|_| rng.next_u32()).collect();
        let slopes: Vec<Vec<f32>> = seeds
            .par_iter()
            .enumerate()
            .map(|(i, &s)| {
                // Batches come in twos that are shifted opposite ways.
                let (mut r, way) = (Mt::new(seeds[i - i % 2]), if i % 2 == 0 { plan.shake } else { -plan.shake });
                let shaken: Vec<f32> = at.iter().zip(&a.scale).map(|(x, c)| x + way * c * r.normal() as f32).collect();
                let each = study(a, &shaken, &lesson(s, plan.lesson), plan.seconds, &aim);
                // Averaged over a dish and its mirror image, a bias to one side gains nothing.
                let both: Vec<[f32; PAIR]> = (0..n)
                    .map(|i| std::array::from_fn(|l| a.scale[i] * (each[i][l] + each[i][l + PAIR])))
                    .collect();
                let part: [f32; PAIR] = std::array::from_fn(|l| {
                    let size = both.iter().map(|v| v[l] * v[l]).sum::<f32>().sqrt();
                    assert!(size.is_finite(), "slope blew up");
                    (plan.clip / size.max(1e-9)).min(1.0) / plan.dishes as f32
                });
                both.iter().map(|v| (0..PAIR).map(|l| v[l] * part[l]).sum()).collect()
            })
            .collect();
        let slope: Vec<f32> = (0..n).map(|i| slopes.iter().map(|s| s[i]).sum()).collect();
        climb.step(a, &mut at, &slope, g, g - fresh);
        from.genes.iter_mut().zip(&at).for_each(|(m, x)| *m += BLEND * (x - *m));
        from.generation += 1;
        if (clock.elapsed() - saved).as_secs() >= 45 || g == plan.gens {
            saved = clock.elapsed();
            let total = report(a, &mut from, plan.lesson, plan.seconds, plan.avb, clock, out);
            let grade = exam(a, &from.genes, 0).grade();
            println!("grade {grade:.1}");
            if grade > best {
                best = grade;
                from.write(a, &out.with_extension("best"));
            }
            if total > peak.0 {
                peak = (total, from.genes.clone());
            } else if total < peak.0 - FALL {
                from.genes.clone_from(&peak.1);
                at.clone_from(&peak.1);
                climb = Climb::new(n, 0.5 * climb.rate, plan.gens);
                fresh = g;
                println!("fell too far, back to the best at rate {}", climb.rate);
            }
        }
    }
    from
}
