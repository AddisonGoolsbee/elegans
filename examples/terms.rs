//! Every part of the training score on many lives, so small drifts show above the luck.
use rayon::prelude::*;
use worm::{brain::Anatomy, evolve::{Genome, examine}, life::{Lesson, Score}};
fn main() {
    let a = Anatomy::load();
    print!("{:>28}", "");
    Score::names().iter().for_each(|n| print!("{n:>9}"));
    println!();
    for path in std::env::args().skip(1) {
        let genes = Genome::read(&a, path.as_ref()).genes;
        let parts: Vec<[f32; worm::life::TERMS]> = (0..8u32).into_par_iter().map(|i| examine(&a, &genes, Lesson::All, 2_000_000 + 24 * i..2_000_024 + 24 * i, 40.0).values()).collect();
        print!("{path:>28}");
        for t in 0..worm::life::TERMS {
            let m = parts.iter().map(|p| p[t]).sum::<f32>() / 8.0;
            print!("{m:>9.3}");
        }
        println!();
        print!("{:>28}", "give or take");
        for t in 0..worm::life::TERMS {
            let m = parts.iter().map(|p| p[t]).sum::<f32>() / 8.0;
            print!("{:>9.3}", (parts.iter().map(|p| (p[t] - m).powi(2)).sum::<f32>() / 56.0).sqrt());
        }
        println!();
    }
}
