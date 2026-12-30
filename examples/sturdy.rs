//! How well a brain does when every gene is changed a little at random.
use rayon::prelude::*;
use worm::{brain::Anatomy, evolve::Genome, life::*, rng::Mt};
fn main() {
    rayon::ThreadPoolBuilder::new().stack_size(64 << 20).build_global().unwrap();
    let a = Anatomy::load();
    for p in std::env::args().skip(1) {
        let g = Genome::read(&a, p.as_ref()).genes;
        for size in [0.0f32, 0.01, 0.03] {
            let all: Vec<f32> = (0..32u32).into_par_iter().map(|s| {
                let mut r = Mt::new(9000 + s);
                let x: Vec<f32> = g.iter().zip(&a.scale).map(|(x, c)| x + size * c * r.normal() as f32).collect();
                live(&a.compile(&x), &setup(1_000_000 + s), 40.0).total(1.0)
            }).collect();
            println!("{p} shaken {size}: {:.2}, worst {:.2}", all.iter().sum::<f32>() / 32.0, all.iter().fold(f32::MAX, |m, x| m.min(*x)));
        }
    }
}
