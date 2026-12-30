//! How long worms back up after a 1 s drop on the nose, with and without salt around.
use worm::{brain::Anatomy, evolve::Genome, life::*, worm::Worm};
fn main() {
    let a = Anatomy::load();
    for p in std::env::args().skip(1) {
        let b = a.compile(&Genome::read(&a, p.as_ref()).genes);
        for (name, peak) in [("no salt", 0.0), ("salt", 60.0)] {
            let mut took = vec![];
            for at in [800, 1600, 2400] {
                for seed in 0..4u32 {
                    let mut d = plate_of(false);
                    let turn: [f32; LANES] = std::array::from_fn(|l| std::f32::consts::TAU * l as f32 / LANES as f32);
                    d.salt[0].x = [3.5; LANES];
                    d.salt[0].tight = [1.0 / (2.0 * 2.5f32.powi(2)); LANES];
                    d.salt[0].peak = [peak; LANES];
                    let mut w = Worm::new([0.0; LANES], [0.0; LANES], turn, &d, 100 + seed);
                    let mut back = [0.0f32; LANES];
                    for k in 0..at + 4000 {
                        d.drip[0] = [if (at..at + 100).contains(&k) { 0.7 } else { 0.0 }; LANES];
                        w.step(&b, &d);
                        (0..LANES).for_each(|l| back[l] += if k >= at && w.body.speed[l] < 0.0 { 0.01 } else { 0.0 });
                    }
                    took.extend(back);
                }
            }
            took.sort_by(f32::total_cmp);
            let long = took.iter().filter(|t| **t > 6.6).count() * 100 / took.len();
            println!("{p} {name:8} backing up: median {:.1} s, 90% under {:.1} s, {long}% over 6.6 s", took[took.len() / 2], took[took.len() * 9 / 10]);
        }
    }
}
