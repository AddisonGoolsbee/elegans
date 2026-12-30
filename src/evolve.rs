//! Evolution strategies: try pairs of opposite random tweaks, move toward the ones that did better.
use crate::brain::Anatomy;
use crate::life::{Score, TERMS, live, setup};
use crate::rng::Mt;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Serialize, Deserialize, Clone)]
pub struct Genome {
    pub generation: usize,
    pub genes: Vec<f32>,
    /// Earlier stages, for replaying the training.
    pub history: Vec<(usize, Vec<f32>)>,
}

impl Genome {
    pub fn read(path: &Path) -> Self {
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
    }

    pub fn write(&self, path: &Path) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let round = |v: &[f32]| v.iter().map(|x| (x * 1e4).round() / 1e4).collect::<Vec<_>>();
        let out = Genome {
            generation: self.generation,
            genes: round(&self.genes),
            history: self.history.iter().map(|(g, v)| (*g, round(v))).collect(),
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

pub fn examine(a: &Anatomy, genes: &[f32], seeds: std::ops::Range<u32>, seconds: f32) -> Score {
    let b = a.compile(genes);
    let n = seeds.len() as f32;
    let all: Vec<[f32; TERMS]> = seeds.into_par_iter().map(|s| live(&b, &setup(s), seconds).values()).collect();
    let mut sum = [0.0; TERMS];
    all.iter().for_each(|v| (0..TERMS).for_each(|i| sum[i] += v[i] / n));
    Score::from_values(sum)
}

pub fn evolve(a: &Anatomy, mut from: Genome, plan: &Plan, out: &Path) -> Genome {
    let n = a.at.len;
    let (mut m, mut v) = (vec![0.0f32; n], vec![0.0f32; n]);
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
        let left = 1.0 - g as f32 / plan.gens as f32;
        let rate = plan.rate * (0.1 + 0.9 * (0.5 - 0.5 * (std::f32::consts::PI * left).cos()));
        for i in 0..n {
            m[i] += 0.1 * (slope[i] - m[i]);
            v[i] += 0.01 * (slope[i] * slope[i] - v[i]);
            let (mh, vh) = (m[i] / (1.0 - 0.9f32.powi(g as i32)), v[i] / (1.0 - 0.99f32.powi(g as i32)));
            from.genes[i] += rate * a.scale[i] * mh / (vh.sqrt() + 1e-6);
            from.genes[i] += 2e-3 * rate * (a.start[i] - from.genes[i]);
        }
        from.generation += 1;
        if g % 20 == 0 || g == plan.gens {
            let s = examine(a, &from.genes, 1_000_000..1_000_016, plan.seconds);
            let parts: Vec<String> =
                Score::names().iter().zip(s.values()).map(|(n, v)| format!("{n} {v:.2}")).collect();
            println!(
                "gen {:4}  {:5.0}s  total {:.2}  {}",
                from.generation,
                clock.elapsed().as_secs_f32(),
                s.total(1.0),
                parts.join("  ")
            );
            from.history.push((from.generation, from.genes.clone()));
            from.write(out);
        }
    }
    from
}
