use worm::brain::{Anatomy, Sense::*};
use worm::evolve::Genome;
use worm::life::{live, setup};

/// Run A once scored well on repellent and touch by crawling blindly.
#[test]
fn numb_worm_earns_nothing_for_sensing() {
    let a = Anatomy::load();
    let g = Genome::read(&a, "models/seed.json".as_ref());
    let b = a.compile(&g.genes).numb(&[FrontTouch, BackTouch, Nose, Repellent, TailRepellent]);
    let runs: Vec<_> = (0..12).map(|s| live(&b, &setup(5_000 + s), 40.0)).collect();
    let skills: [fn(&worm::life::Score) -> f32; 3] = [|s| s.front, |s| s.back, |s| s.repellent];
    for f in skills {
        let mean = runs.iter().map(f).sum::<f32>() / 12.0;
        assert!(mean.abs() < 0.1, "{mean}");
    }
}
