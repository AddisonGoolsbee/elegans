//! Whether stepping along the slopes of one part of the score makes that part better, on lives the slopes never saw.
//! BRAIN, then any of part:keep:clip or part=price,part=price:keep:clip.
use rayon::prelude::*;
use worm::{brain::Anatomy, evolve::{Genome, examine}, life::{Lesson, PAIR, Score, TERMS, learn::{Aim, priced, study}, lesson}};
const LIVES: u32 = 64;
/// Mean change of a gene, in units of its scale.
const STEP: f32 = 0.002;
fn main() {
    let a = Anatomy::load();
    let mut args = std::env::args().skip(1);
    let genes = Genome::read(&a, args.next().unwrap().as_ref()).genes;
    let names = Score::names();
    let see = |g: &[f32]| examine(&a, g, Lesson::All, 3_000_000..3_000_192, 40.0).values();
    print!("{:>34} {:>8} {:>8}", "slope of", "clipped", "agree");
    names.iter().for_each(|n| print!("{n:>9}"));
    println!("   change from a step back to a step ahead");
    for what in args {
        let p: Vec<&str> = what.split(':').collect();
        let (keep, clip): (f32, f32) = (p[1].parse().unwrap(), p[2].parse().unwrap());
        let price: [f32; TERMS] = match names.iter().position(|n| *n == p[0]) {
            Some(t) => std::array::from_fn(|i| if i == t { 1.0 } else { 0.0 }),
            None => priced(12.0, if p[0] == "all" { "" } else { p[0] }),
        };
        let each: Vec<(Vec<f32>, f32)> = (0..LIVES).into_par_iter().map(|s| {
            let v = study(&a, &genes, &lesson(4_000_000 + s, Lesson::All), 40.0, &Aim { price, keep }).0;
            let both: Vec<[f32; PAIR]> = v.iter().zip(&a.scale).map(|(x, c)| std::array::from_fn(|l| c * (x[l] + x[l + PAIR]))).collect();
            let part: [f32; PAIR] = std::array::from_fn(|l| (clip / both.iter().map(|v| v[l] * v[l]).sum::<f32>().sqrt().max(1e-9)).min(1.0));
            (both.iter().map(|v| (0..PAIR).map(|l| v[l] * part[l]).sum()).collect(), part.iter().filter(|p| **p < 1.0).count() as f32 / PAIR as f32)
        }).collect();
        let mean = |r: std::ops::Range<usize>| -> Vec<f32> { (0..genes.len()).map(|i| each[r.clone()].iter().map(|e| e.0[i]).sum::<f32>() / r.len() as f32).collect() };
        let (all, one, two) = (mean(0..LIVES as usize), mean(0..LIVES as usize / 2), mean(LIVES as usize / 2..LIVES as usize));
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
        // The way Adam would step: each gene by how steady its slope is.
        let step: Vec<f32> = (0..genes.len()).map(|i| all[i] / (each.iter().map(|e| e.0[i] * e.0[i]).sum::<f32>() / LIVES as f32).sqrt().max(1e-9)).collect();
        let size = (dot(&step, &step) / step.len() as f32).sqrt();
        let moved = |by: f32| -> Vec<f32> { (0..genes.len()).map(|i| genes[i] + by * a.scale[i] * step[i] / size).collect() };
        let (up, down) = (see(&moved(STEP)), see(&moved(-STEP)));
        print!("{what:>34} {:>7.0}% {:>8.2}", 100.0 * each.iter().map(|e| e.1).sum::<f32>() / LIVES as f32, dot(&one, &two) / (dot(&one, &one) * dot(&two, &two)).sqrt());
        up.iter().zip(&down).for_each(|(u, d)| print!("{:>9.3}", u - d));
        println!();
    }
}
