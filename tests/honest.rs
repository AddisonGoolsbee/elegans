use worm::brain::{Anatomy, Sense::*};
use worm::evolve::{Genome, examine};
use worm::life::{Score, live, setup};

#[test]
fn numb_worm_finds_no_salt() {
    let a = Anatomy::load();
    let g = Genome::read(&a, "models/seed.json".as_ref());
    let b = a.compile(&g.genes).numb(&[SaltUp, SaltDown]);
    let mean = (0..12).map(|s| live(&b, &setup(5_000 + s), 60.0).salt).sum::<f32>() / 12.0;
    assert!(mean < 0.1, "{mean}");
}

#[test]
fn still_worm_earns_nothing() {
    let a = Anatomy::load();
    let mut g = Genome::start(&a).genes;
    a.sections().iter().filter(|s| s.0 == "muscle").for_each(|s| g[s.1.clone()].fill(-4.0));
    let s: Score = examine(&a, &g, 0..2, 30.0);
    assert!(s.shape < 0.05, "{s:?}");
}
