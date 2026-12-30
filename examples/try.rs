use std::path::Path;
use worm::{brain::Anatomy, evolve::*};
fn main() {
    let v: Vec<f32> = std::env::args().skip(2).map(|x| x.parse().unwrap()).collect();
    let out = std::env::args().nth(1).unwrap();
    let a = Anatomy::load();
    let from = if Path::new(&out).exists() { Genome::read(Path::new(&out)) } else { Genome { generation: 0, genes: a.start.clone(), history: vec![(0, a.start.clone())] } };
    println!("{:?}", examine(&a, &from.genes, 1_000_000..1_000_016, v[4]));
    evolve(&a, from, &Plan { pairs: v[0] as usize, gens: v[1] as usize, sigma: v[2], rate: v[3], seconds: v[4], seeking: v[5], seed: 1 }, Path::new(&out));
}
