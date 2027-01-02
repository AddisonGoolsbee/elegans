//! Worm steps a second for a life and for `study` on it, to set next to the JAX copy in `train/speed.py`.
//! `cargo run --release --example pace -- <worms, a multiple of 16> <seconds>`
use rayon::prelude::*;
use std::time::Instant;
use worm::brain::Anatomy;
use worm::evolve::Genome;
use worm::life::learn::{Aim, study};
use worm::life::{LANES, TERMS, live, setup};

fn main() {
    let args: Vec<f32> = std::env::args().skip(1).map(|a| a.parse().unwrap()).collect();
    let (worms, seconds) = (args[0] as usize, args[1]);
    let a = Anatomy::load();
    let g = Genome::read(&a, "tests/brain.json".as_ref()).genes;
    let b = a.compile(&g);
    let seeds: Vec<u32> = (1..=(worms / LANES) as u32).collect();
    let steps = (worms as f32 * seconds / 0.01) as f64;
    let t = Instant::now();
    seeds.par_iter().for_each(|&s| {
        live(&b, &setup(s), seconds);
    });
    let forward = steps / t.elapsed().as_secs_f64();
    let price: [f32; TERMS] = std::array::from_fn(|i| if i == 0 { 1.0 } else { 0.0 });
    let t = Instant::now();
    seeds.par_iter().for_each(|&s| {
        study(&a, &g, &setup(s), seconds, &Aim { price, keep: 1.0 });
    });
    let slopes = steps / t.elapsed().as_secs_f64();
    println!("{worms} worms, {seconds} s, {} threads: forward {forward:.0} steps/s, study {slopes:.0} steps/s", rayon::current_num_threads());
}
