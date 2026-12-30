//! What each kind of dish adds to the score, and how much one window of each request is worth.
use worm::{brain::Anatomy, evolve::Genome, life::*};
fn main() {
    let a = Anatomy::load();
    let b = a.compile(&Genome::read(&a, std::env::args().nth(1).unwrap().as_ref()).genes);
    let mut sum = [[0.0f32; TERMS]; 2];
    let mut all = vec![];
    for seed in 0..32u32 {
        let v = live(&b, &setup(1_000_000 + seed), 40.0);
        (0..TERMS).for_each(|i| sum[seed as usize % 2][i] += v.values()[i] / 16.0);
        all.push(v.total(1.0));
    }
    all.sort_by(f32::total_cmp);
    println!("{:?}", Score::names());
    sum.iter().for_each(|s| println!("{}", s.map(|x| format!("{x:7.2}")).concat()));
    println!("total per batch: worst {:.1}, 25% {:.1}, median {:.1}, best {:.1}", all[0], all[8], all[16], all[31]);
}
