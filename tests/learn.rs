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
    // An even and an odd batch, which have different tasks. Each asks for everything within 14 s
    // but touches on the tail, which a third one has.
    for (dishes, name) in [6, 15]
        .into_iter()
        .flat_map(|d| ["shape", "straight", "salt", "back", "joints", "turn", "heed", "quiet", "cells"].map(|n| (d, n)))
        .chain([(11, "heed")])
    {
        let set = setup(dishes);
        let term = Score::names().iter().position(|n| *n == name).unwrap();
        let price: [f32; TERMS] = std::array::from_fn(|i| if i == term { 1.0 } else { 0.0 });
        let slopes = study(&a, &g, &set, SECONDS, &Aim { price, keep: 1.0 });
        let slope: Vec<f32> = slopes.iter().map(|s| s.iter().sum()).collect();
        let mut done = vec![];
        live_while(&a.compile(&g), &set, SECONDS, &mut done);
        let (mut off, mut size) = (0.0f32, 0.0f32);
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
            off += (measured - told).powi(2);
            size += measured * measured;
        }
        if size == 0.0 {
            assert!(dishes != 11 && name == "heed", "nothing asks for {name} in dishes {dishes}");
            continue;
        }
        let miss = (off / size).sqrt();
        println!("dishes {dishes}, {name} misses by {miss:.3}");
        assert!(miss < 0.08, "{name}: {miss}");
    }
}
