use worm::brain::Anatomy;
use worm::evolve::Genome;
use worm::life::learn::{Aim, study};
use worm::life::{Score, TERMS, live, setup};
use worm::rng::Mt;

const SECONDS: f32 = 14.0;
const NUDGES: [f32; 4] = [1e-5, 1.5e-5, 2e-5, 3e-5];

#[test]
fn slopes_match_small_changes() {
    let a = Anatomy::load();
    // Not the published brain: one near a tipping point has slopes too short to measure.
    let mut g = Genome::read(&a, "tests/brain.json".as_ref()).genes;
    // Tiring has a corner at zero.
    a.sections()
        .iter()
        .filter(|s| s.0 == "fatigue")
        .for_each(|s| g[s.1.clone()].iter_mut().for_each(|x| *x = x.max(0.05)));
    // An even and an odd batch, which have different tasks. Each asks for everything within 14 s.
    for (dishes, name) in [6, 21]
        .into_iter()
        .flat_map(|d| ["shape", "straight", "salt", "back", "joints", "turn", "heed"].map(|n| (d, n)))
    {
        let set = setup(dishes);
        let term = Score::names().iter().position(|n| *n == name).unwrap();
        let price: [f32; TERMS] = std::array::from_fn(|i| if i == term { 1.0 } else { 0.0 });
        let slopes = study(&a, &g, &set, SECONDS, &Aim { price, keep: 1.0 });
        let slope: Vec<f32> = slopes.iter().map(|s| s.iter().sum()).collect();
        let (mut off, mut size) = (0.0f32, 0.0f32);
        for seed in 0..12 {
            let mut r = Mt::new(seed);
            let e: Vec<f32> = g.iter().map(|_| r.normal() as f32).collect();
            let at = |s: f32| {
                let x: Vec<f32> = g.iter().zip(&e).map(|(g, e)| g + s * e).collect();
                live(&a.compile(&x), &set, SECONDS).values()[term]
            };
            // Several step sizes, because rounding swamps the small ones, and the large ones tip a worm
            // into backing up or out of it.
            let measured = NUDGES
                .map(|n| (at(n) - at(-n)) / (2.0 * n))
                .iter()
                .sum::<f32>()
                / NUDGES.len() as f32;
            let told: f32 = slope.iter().zip(&e).map(|(s, e)| s * e).sum();
            off += (measured - told).powi(2);
            size += measured * measured;
        }
        if size == 0.0 {
            assert!(dishes == 6 && name == "heed", "nothing asks for {name} in dishes {dishes}");
            continue;
        }
        let miss = (off / size).sqrt();
        println!("dishes {dishes}, {name} misses by {miss:.3}");
        assert!(miss < 0.08, "{name}: {miss}");
    }
}
