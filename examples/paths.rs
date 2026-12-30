//! Paths of 48 worms toward salt, as JSON, for looking at.
use worm::{brain::Anatomy, evolve::Genome, life::*, worm::Worm};
fn main() {
    let a = Anatomy::load();
    let b = a.compile(&Genome::read(&a, std::env::args().nth(1).unwrap().as_ref()).genes);
    let mut out = vec![];
    for seed in 70..74 {
        let s = setup(seed);
        let mut w = Worm::new([0.0; LANES], [0.0; LANES], s.heading, &s.dish, seed);
        let mut p = vec![vec![]; LANES];
        for k in 0..12000 {
            w.step(&b, &s.dish);
            if k % 20 == 0 {
                (0..LANES).filter(|&l| s.task(l) == Task::Salt).for_each(|l| p[l].push([w.body.center[0][l], w.body.center[1][l]]));
            }
        }
        (0..LANES).filter(|&l| s.task(l) == Task::Salt).for_each(|l| out.push((s.dish.salt[0].x[l], s.dish.salt[0].y[l], s.heading[l], std::mem::take(&mut p[l]))));
    }
    println!("{}", serde_json::to_string(&out).unwrap());
}
