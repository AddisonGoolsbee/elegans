//! What worms do when the salt everywhere fades or rises, and whether they stay at salt once there.
use worm::{brain::{Anatomy, DT}, evolve::Genome, life::*, worm::Worm};
fn main() {
    let a = Anatomy::load();
    for p in std::env::args().skip(1) {
        let b = a.compile(&Genome::read(&a, p.as_ref()).genes);
        for (name, rate, long) in [("steady", 0.0, 400), ("fades 1 s", -0.1, 100), ("fades 4 s", -0.1, 400), ("fades 8 s", -0.1, 800), ("rises 4 s", 0.1, 400)] {
            let mut back = [[0.0f32; LANES]; 4];
            for seed in 0..4u32 {
                let mut d = plate_of(false);
                let mut w = Worm::new([0.0; LANES], [0.0; LANES], [0.0; LANES], &d, 500 + seed);
                for k in 0..3200usize {
                    let t = k.saturating_sub(2000 + 11 * seed as usize).min(long) as f32 * DT;
                    d.salt_base = [30.0 * (rate * t).exp(); LANES];
                    w.step(&b, &d);
                    (0..LANES).for_each(|l| back[seed as usize][l] += if k >= 2000 && w.body.speed[l] < -0.05 { DT } else { 0.0 });
                }
            }
            let all = back.as_flattened();
            println!("{p} salt {name}: {} of 64 back up over 1 s, mean {:.1} s", all.iter().filter(|t| **t > 1.0).count(), all.iter().sum::<f32>() / 64.0);
        }
        for sigma in [1.5f32, 2.0, 2.5] {
            let (mut reached, mut left, mut mean) = (0, 0, 0.0);
            for seed in 0..4u32 {
                let mut d = plate_of(false);
                let turn: [f32; LANES] = std::array::from_fn(|l| 0.2 * (l as f32 - 7.5));
                d.salt[0].x = [1.3 * sigma; LANES];
                d.salt[0].tight = [1.0 / (2.0 * sigma * sigma); LANES];
                d.salt[0].peak = [60.0; LANES];
                let mut w = Worm::new([0.0; LANES], [0.0; LANES], turn, &d, 600 + seed);
                let mut near = [f32::MAX; LANES];
                let mut late = [0.0f32; LANES];
                for k in 0..24000 {
                    w.step(&b, &d);
                    for l in 0..LANES {
                        let r = (w.body.head[0][l] - 1.3 * sigma).hypot(w.body.head[1][l]);
                        near[l] = near[l].min(r);
                        late[l] += if k >= 21000 { r / 3000.0 } else { 0.0 };
                    }
                }
                for l in (0..LANES).filter(|&l| near[l] < 0.8) {
                    reached += 1;
                    left += (late[l] > 3.0 * sigma) as u32;
                    mean += late[l].min(3.0 * sigma);
                }
            }
            println!("{p} salt drop {sigma} mm wide: {reached} of 64 reach it, {left} of those leave for good, distance after 4 minutes {:.1} mm", mean / reached as f32);
        }
    }
}
