use worm::brain::Anatomy;
use worm::evolve::Genome;
use worm::life::learn::{Aim, mirror, study};
use worm::life::{LANES, Score, TERMS, live, setup};
use worm::rng::Mt;

const SECONDS: f32 = 12.0;

/// Only terms that `learn` follows exactly. The rest have smooth stand-ins.
#[test]
fn slopes_match_small_changes() {
    let a = Anatomy::load();
    let mut g = Genome::read(&a, "models/seed.json".as_ref()).genes;
    // Tiring has a corner at zero.
    a.sections().iter().filter(|s| s.0 == "fatigue").for_each(|s| g[s.1.clone()].fill(0.5));
    let set = setup(3);
    for (name, nudge) in [("crawl", 2e-3), ("salt", 1e-3), ("heat", 1e-3), ("pump", 2e-3), ("work", 2e-3), ("wave", 1e-3)] {
        let term = Score::names().iter().position(|n| *n == name).unwrap();
        let price: [f32; TERMS] = std::array::from_fn(|i| if i == term { 1.0 } else { 0.0 });
        let slopes = study(&a, &g, &set, SECONDS, &Aim { price, keep: 1.0, say: [1.0; LANES] });
        let slope: Vec<f32> = slopes.iter().map(|s| s.iter().sum()).collect();
        let (mut off, mut size) = (0.0f32, 0.0f32);
        for seed in 0..12 {
            let mut r = Mt::new(seed);
            let e: Vec<f32> = g.iter().map(|_| r.normal() as f32).collect();
            let at = |s: f32| {
                let x: Vec<f32> = g.iter().zip(&e).map(|(g, e)| g + s * nudge * e).collect();
                live(&a.compile(&x), &set, SECONDS).values()[term]
            };
            let measured = (at(1.0) - at(-1.0)) / (2.0 * nudge);
            let told: f32 = slope.iter().zip(&e).map(|(s, e)| s * e).sum();
            off += (measured - told).powi(2);
            size += measured * measured;
        }
        let miss = (off / size).sqrt();
        println!("{name} misses by {miss:.3}");
        assert!(miss < 0.15, "{name}: {miss}");
    }
}

#[test]
fn mirroring_twice_changes_nothing() {
    let s = setup(5);
    let t = mirror(&mirror(&s));
    for l in 0..LANES {
        assert!((s.dish.salt[0].x[l] - t.dish.salt[0].x[l]).abs() < 1e-4);
        assert!((s.dish.lawn[0].y[l] - t.dish.lawn[0].y[l]).abs() < 1e-4);
    }
}
