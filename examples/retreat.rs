//! How long the first reversal after a 1 s drop on the nose lasts, with and without salt around, and the
//! longest of any reversal in the 40 s after.
use worm::{brain::Anatomy, evolve::Genome, life::*, worm::Worm};
fn main() {
    let a = Anatomy::load();
    for p in std::env::args().skip(1) {
        let b = a.compile(&Genome::read(&a, p.as_ref()).genes);
        for (name, peak) in [("no salt", 0.0), ("salt", 60.0)] {
            let mut took = vec![];
            let mut longest = vec![];
            for at in [800, 1600, 2400] {
                for seed in 0..4u32 {
                    let mut d = plate_of(false);
                    let turn: [f32; LANES] = std::array::from_fn(|l| std::f32::consts::TAU * l as f32 / LANES as f32);
                    d.salt[0].x = [3.5; LANES];
                    d.salt[0].tight = [1.0 / (2.0 * 2.5f32.powi(2)); LANES];
                    d.salt[0].peak = [peak; LANES];
                    let mut w = Worm::new([0.0; LANES], [0.0; LANES], turn, &d, 100 + seed);
                    let mut back = [0.0f32; LANES];
                    let mut run = [0.0f32; LANES];
                    let mut first = [0.0f32; LANES];
                    for k in 0..at + 4000 {
                        d.drip[0] = [if (at..at + 100).contains(&k) { 0.7 } else { 0.0 }; LANES];
                        w.step(&b, &d);
                        for l in (0..LANES).filter(|_| k >= at) {
                            if w.body.speed[l] < 0.0 {
                                run[l] += 0.01;
                                back[l] = back[l].max(run[l]);
                            } else {
                                if run[l] > 1.0 && first[l] == 0.0 {
                                    first[l] = run[l];
                                }
                                run[l] = 0.0;
                            }
                        }
                    }
                    took.extend((0..LANES).map(|l| if first[l] == 0.0 { run[l] } else { first[l] }));
                    longest.extend(back);
                }
            }
            took.sort_by(f32::total_cmp);
            longest.sort_by(f32::total_cmp);
            let long = took.iter().filter(|t| **t > 6.6).count() * 100 / took.len();
            println!("{p} {name:8} backing up: median {:.1} s, 90% under {:.1} s, {long}% over 6.6 s; longest reversal after it: median {:.1} s, worst {:.1} s", took[took.len() / 2], took[took.len() * 9 / 10], longest[longest.len() / 2], longest[longest.len() - 1]);
        }
    }
}
