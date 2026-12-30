//! Whether worms turn back from weak and slow repellent, and whether they crawl through a patch.
use worm::{brain::{Anatomy, DT}, evolve::Genome, life::*, worm::Worm};
fn main() {
    let a = Anatomy::load();
    for p in std::env::args().skip(1) {
        let b = a.compile(&Genome::read(&a, p.as_ref()).genes);
        let mut line = format!("{p} back up:");
        for (strong, rise) in [(0.02f32, 1), (0.05, 1), (0.1, 1), (0.3, 1), (0.3, 200), (0.3, 500), (1.0, 500)] {
            let mut n = 0;
            for seed in 0..4u32 {
                let mut d = plate_of(false);
                let mut w = Worm::new([0.0; LANES], [0.0; LANES], [0.0; LANES], &d, 800 + seed);
                let at = 1500 + 23 * seed as usize;
                let mut back = [0.0f32; LANES];
                for k in 0..at + 700 {
                    d.drip[0] = [if (at..at + rise.max(100)).contains(&k) { strong * ((k - at + 1) as f32 / rise as f32).min(1.0) } else { 0.0 }; LANES];
                    w.step(&b, &d);
                    if k >= at { (0..LANES).for_each(|l| back[l] += if w.body.speed[l] < -0.05 { DT } else { 0.0 }) }
                }
                n += back.iter().filter(|t| **t > 0.5).count();
            }
            line += &format!("  {strong} over {} s {n}", rise as f32 * DT);
        }
        println!("{line} of 64");
    }
}
