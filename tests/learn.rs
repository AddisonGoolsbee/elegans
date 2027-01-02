use rayon::prelude::*;
use worm::brain::Anatomy;
use worm::evolve::Genome;
use worm::life::learn::{Aim, study};
use worm::life::{Done, Score, TERMS, live_while, setup};
use worm::rng::Mt;

const SECONDS: f32 = 14.0;
const NUDGES: [f32; 5] = [1e-5, 2e-5, 3e-5, 5e-5, 1e-4];

#[test]
fn slopes_match_small_changes() {
    let a = Anatomy::load();
    // Not the published brain: one near a tipping point has slopes too short to measure.
    let mut g = Genome::read(&a, "tests/brain.json".as_ref()).genes;
    // Changes past a limit do nothing, so start just inside.
    g.iter_mut().zip(a.limits()).for_each(|(g, [lo, hi])| *g = g.max(lo + 0.05).min(hi - 0.05));
    // The first few even and odd batches, which have different tasks, that ask for everything within 14 s.
    // Touches on the tail only come in odd ones.
    let now = a.compile(&g);
    let full = |seed: &u32| {
        let asks = live_while(&now, &setup(*seed), SECONDS, &mut Done::default()).values();
        Score::names().iter().zip(asks).all(|(name, x)| !["back", "turn", "heed"].contains(name) || x != 0.0 || *name == "heed" && seed % 2 == 0)
    };
    for first in [1, 2] {
        let batches: Vec<u32> = (first..60).step_by(2).filter(full).take(5).collect();
        for name in ["shape", "straight", "salt", "back", "joints", "turn", "heed", "quiet", "cells"] {
            if first == 2 && name == "heed" {
                continue;
            }
            let mut misses: Vec<f32> = batches.par_iter().map(|&b| miss(&a, &g, b, name)).collect();
            misses.sort_by(f32::total_cmp);
            println!("{name} misses by {misses:.3?} in {batches:?}");
            // In some batches the smallest step tips a worm into doing something else. Wrong slopes miss in all of them.
            assert!(misses[1] < 0.035, "{name}: {misses:?}");
        }
    }
    // Batches with repellent lying on the plate.
    let batches: Vec<u32> = (2..60).step_by(3).take(5).collect();
    for name in ["clean", "steer", "shape"] {
        let mut misses: Vec<f32> = batches.par_iter().map(|&b| miss(&a, &g, b, name)).collect();
        misses.sort_by(f32::total_cmp);
        println!("{name} misses by {misses:.3?} in {batches:?}");
        assert!(misses[1] < 0.035, "{name}: {misses:?}");
    }
}

/// How far the slopes of one skill are from what small changes to the genes do, as a share of it. The median over
/// ways to change them, because a few tip a worm over even at the smallest step.
fn miss(a: &Anatomy, g: &[f32], batch: u32, name: &str) -> f32 {
    let set = setup(batch);
    let term = Score::names().iter().position(|n| *n == name).unwrap();
    let price: [f32; TERMS] = std::array::from_fn(|i| if i == term { 1.0 } else { 0.0 });
    let slopes = study(a, g, &set, SECONDS, &Aim { price, keep: 1.0 }).0;
    let slope: Vec<f32> = slopes.iter().map(|s| s.iter().sum()).collect();
    let mut done = Done::default();
    live_while(&a.compile(g), &set, SECONDS, &mut done);
    let (mut off, mut size) = (vec![], 0.0f32);
    for seed in 0..12 {
        let mut r = Mt::new(seed);
        let e: Vec<f32> = g.iter().map(|_| r.normal() as f32).collect();
        let moved = |s: f32| -> Vec<f32> { g.iter().zip(&e).map(|(g, e)| g + s * e).collect() };
        // Several step sizes, because rounding swamps the small ones, and the large ones tip a worm
        // into backing up or out of it. Wrong slopes miss at every size, so the second best tells them apart.
        // Large genes round their step, so slopes follow the real one.
        let mut tries = NUDGES.map(|n| {
            let (up, down) = (moved(n), moved(-n));
            let score = |g: &[f32]| live_while(&a.compile(g), &set, SECONDS, &mut done.clone()).values()[term];
            let measured = (score(&up) - score(&down)) / (2.0 * n);
            let told = slope.iter().zip(up.iter().zip(&down)).map(|(s, (u, d))| s * (u - d)).sum::<f32>() / (2.0 * n);
            (measured, (measured - told).abs())
        });
        tries.sort_by(|a, b| a.1.total_cmp(&b.1));
        let (measured, by) = tries[1];
        off.push(by);
        size += measured * measured;
    }
    assert!(size > 0.0, "nothing asks for {name} in batch {batch}");
    off.sort_by(f32::total_cmp);
    off[off.len() / 2] / (size / off.len() as f32).sqrt()
}
