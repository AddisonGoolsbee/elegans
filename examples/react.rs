//! What each brain does when someone plays with it on the page: react a.json b.json ...
use worm::{brain::*, evolve::Genome, web::*};

const T: usize = 6;

fn speed(s: &mut Stage, seconds: usize) -> f32 {
    let mut sum = 0.0;
    for _ in 0..seconds * 10 {
        stage_step(s, 10);
        sum += unsafe { *stage_look(s).add(1) };
    }
    sum / (seconds * 10) as f32
}

fn main() {
    let a = Anatomy::load();
    let ids = |c: &[&str]| c.iter().flat_map(|c| worm::lab::class_members(&a, c)).collect::<Vec<_>>();
    for path in std::env::args().skip(1) {
        let g = Genome::read(&a, path.as_ref()).genes;
        let mut out = vec![vec![]; 6];
        for seed in 0..T as u32 {
            let fresh = || {
                let s = unsafe { &mut *stage_new(seed) };
                unsafe { std::ptr::copy_nonoverlapping(g.as_ptr(), stage_genes(s), g.len()) };
                stage_think(s);
                stage_step(s, 2000);
                s
            };
            let s = fresh();
            out[0].push(speed(s, 10));
            stage_poke(s, 0);
            out[1].push(speed(s, 4));
            let s = fresh();
            stage_poke(s, 1);
            out[2].push(speed(s, 4));
            let s = fresh();
            ids(&["AVA", "AVD", "AVE"]).iter().for_each(|&i| stage_drive(s, i as u32, 6.0));
            ids(&["AVB"]).iter().for_each(|&i| stage_drive(s, i as u32, -6.0));
            speed(s, 2);
            out[3].push(speed(s, 6));
            let s = fresh();
            let o = unsafe { std::slice::from_raw_parts(stage_look(s), OUT) };
            stage_place(s, 2, o[4] + 1.0 * (o[4] - o[8]) / 0.08, o[5] + 1.0 * (o[5] - o[9]) / 0.08);
            out[4].push(speed(s, 6));
            let s = fresh();
            stage_flood(s, 1);
            out[5].push(speed(s, 6));
        }
        println!("{path}");
        for (n, v) in ["alone", "head poke", "tail poke", "AVA on", "repellent ahead", "water"].iter().zip(&out) {
            println!("  {n:16} {}", v.iter().map(|x| format!("{x:6.2}")).collect::<String>());
        }
    }
}
