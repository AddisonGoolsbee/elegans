use worm::brain::Anatomy;
use worm::evolve::Genome;
use worm::life::learn::{Aim, study};
use worm::life::{Score, TERMS, live_while, setup};
use worm::rng::Mt;

const SECONDS: f32 = 14.0;
const NUDGES: [f32; 4] = [1e-5, 1.5e-5, 2e-5, 3e-5];

#[test]
fn slopes_match_small_changes() {
    let a = Anatomy::load();
    // Not the published brain: one near a tipping point has slopes too short to measure.
    let mut g = Genome::read(&a, "tests/brain.json".as_ref()).genes;
    // Changes past a limit do nothing, so start just inside.
    g.iter_mut().zip(a.limits()).for_each(|(g, [lo, hi])| *g = g.max(lo + 0.05).min(hi - 0.05));
    // The first even and the first odd batch, which have different tasks, that ask for everything within 14 s.
    // Touches on the tail only come in odd ones.
    let now = a.compile(&g);
    let full = |seed: &u32| {
        let asks = live_while(&now, &setup(*seed), SECONDS, &mut vec![]).values();
        Score::names().iter().zip(asks).all(|(name, x)| !["back", "turn", "heed"].contains(name) || x != 0.0 || *name == "heed" && seed % 2 == 0)
    };
    for (dishes, name) in [(2..40).step_by(2).find(full), (1..40).step_by(2).find(full)]
        .into_iter()
        .flat_map(|d| ["shape", "straight", "salt", "back", "joints", "turn", "heed", "quiet", "cells"].map(|n| (d.unwrap(), n)))
    {
        let set = setup(dishes);
        let term = Score::names().iter().position(|n| *n == name).unwrap();
        let price: [f32; TERMS] = std::array::from_fn(|i| if i == term { 1.0 } else { 0.0 });
        let slopes = study(&a, &g, &set, SECONDS, &Aim { price, keep: 1.0 });
        let slope: Vec<f32> = slopes.iter().map(|s| s.iter().sum()).collect();
        let mut done = vec![];
        live_while(&a.compile(&g), &set, SECONDS, &mut done);
        let (mut off, mut size) = (vec![], 0.0f32);
        for seed in 0..12 {
            let mut r = Mt::new(seed);
            let e: Vec<f32> = g.iter().map(|_| r.normal() as f32).collect();
            let moved = |s: f32| -> Vec<f32> { g.iter().zip(&e).map(|(g, e)| g + s * e).collect() };
            // Several step sizes, because rounding swamps the small ones, and the large ones tip a worm
            // into backing up or out of it. Large genes round their step, so slopes follow the real one.
            let (mut measured, mut told) = (0.0, 0.0);
            for n in NUDGES {
                let (up, down) = (moved(n), moved(-n));
                let score = |g: &[f32]| live_while(&a.compile(g), &set, SECONDS, &mut done.clone()).values()[term];
                let share = 1.0 / (2.0 * n * NUDGES.len() as f32);
                measured += share * (score(&up) - score(&down));
                told += share * slope.iter().zip(up.iter().zip(&down)).map(|(s, (u, d))| s * (u - d)).sum::<f32>();
            }
            off.push((measured - told).abs());
            size += measured * measured;
        }
        if size == 0.0 {
            assert!(dishes % 2 == 0 && name == "heed", "nothing asks for {name} in dishes {dishes}");
            continue;
        }
        // The median way to change the genes, because a few ways tip a worm over even at the smallest step.
        off.sort_by(f32::total_cmp);
        let miss = off[off.len() / 2] / (size / off.len() as f32).sqrt();
        println!("dishes {dishes}, {name} misses by {miss:.3}");
        assert!(miss < 0.05, "{name}: {miss}");
    }
}
