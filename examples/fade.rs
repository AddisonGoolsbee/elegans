//! What worms do when the salt everywhere fades or rises, and whether they stay at salt once there.
use worm::{brain::{Anatomy, DT}, evolve::Genome, life::*, worm::Worm};
fn main() {
    let a = Anatomy::load();
    for p in std::env::args().skip(1) {
        let b = a.compile(&Genome::read(&a, p.as_ref()).genes);
        for (name, rate, long) in [("steady", 0.0, 400), ("fades 1 s", -0.1, 100), ("fades 4 s", -0.1, 400), ("fades 8 s", -0.1, 800), ("rises 4 s", 0.1, 400)] {
            let mut back = [[0.0f32; LANES]; 4];
            let (mut runs, mut run) = (vec![], [0.0f32; LANES]);
            for seed in 0..4u32 {
                let mut d = plate_of(false);
                let mut w = Worm::new([0.0; LANES], [0.0; LANES], [0.0; LANES], &d, 500 + seed);
                for k in 0..3200usize {
                    let t = k.saturating_sub(2000 + 11 * seed as usize).min(long) as f32 * DT;
                    d.salt_base = [30.0 * (rate * t).exp(); LANES];
                    w.step(&b, &d);
                    for l in 0..LANES {
                        if k >= 2000 && w.body.speed[l] < 0.0 {
                            back[seed as usize][l] += DT;
                            run[l] += DT;
                        } else {
                            if run[l] > 0.5 { runs.push(run[l]) }
                            run[l] = 0.0;
                        }
                    }
                }
            }
            let all = back.as_flattened();
            runs.sort_by(f32::total_cmp);
            let at = |q: usize| runs.get(runs.len() * q / 100).copied().unwrap_or(0.0);
            println!("{p} salt {name}: {} of 64 back up over 1 s; {} reversals, median {:.1} s, 90% under {:.1} s", all.iter().filter(|t| **t > 1.0).count(), runs.len(), at(50), at(90));
        }
        for sigma in [1.5f32, 2.0, 2.5] {
            let (mut reached, mut left, mut mean) = (0, 0, 0.0);
            let mut off: Vec<[f32; 3]> = vec![];
            let mut long = vec![];
            for seed in 0..4u32 {
                let mut d = plate_of(false);
                let turn: [f32; LANES] = std::array::from_fn(|l| 0.2 * (l as f32 - 7.5));
                d.salt[0].x = [1.3 * sigma; LANES];
                d.salt[0].tight = [1.0 / (2.0 * sigma * sigma); LANES];
                d.salt[0].peak = [60.0; LANES];
                let mut w = Worm::new([0.0; LANES], [0.0; LANES], turn, &d, 600 + seed);
                off.iter_mut().filter(|o| o[2] >= 0.0).for_each(|o| o[2] = 99.0);
                let mut near = [f32::MAX; LANES];
                let mut late = [0.0f32; LANES];
                let mut since = [0usize; LANES];
                let mut was: Vec<[[f32; 3]; LANES]> = vec![];
                for k in 0..24000 {
                    w.step(&b, &d);
                    let v = &w.body;
                    was.push(std::array::from_fn(|l| [v.center[0][l], v.center[1][l], v.angle.iter().map(|a| a[l]).sum::<f32>() / 25.0]));
                    // Degrees between where it heads and the salt, over the stride before and the one 3.6 s after.
                    let aim = |k: usize, l: usize| {
                        let turn = (k - 182..k).map(|i| was[i][l][2]).sum::<f32>() / 182.0;
                        let to = (-was[k][l][1]).atan2(1.3 * sigma - was[k][l][0]);
                        (turn - to).sin().atan2((turn - to).cos()).to_degrees()
                    };
                    for l in 0..LANES {
                        if v.speed[l] < 0.0 { since[l] += 1 } else if since[l] > 0 && since[l] < 10_000 {
                            if since[l] > 50 { long.push(since[l] as f32 * DT) }
                            if since[l] > 100 && k - since[l] > 200 { off.push([aim(k - since[l], l), k as f32, l as f32]) }
                            since[l] = 0;
                        }
                        for o in off.iter_mut().filter(|o| o[2] == l as f32 && o[1] as usize + 546 == k) {
                            *o = [o[0], aim(k, l), -1.0];
                        }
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
            long.sort_by(f32::total_cmp);
            if let Some(worst) = long.last() {
                println!("{p}   {} reversals, median {:.1} s, 90% under {:.1} s, worst {worst:.1} s", long.len(), long[long.len() / 2], long[long.len() * 9 / 10]);
            }
            let done: Vec<_> = off.iter().filter(|o| o[2] < 0.0).collect();
            for (name, side) in [("belly", -1.0f32), ("back", 1.0)] {
                // Salt to the belly side means the heading is off to the back side.
                let q: Vec<_> = done.iter().filter(|o| o[0] * -side > 0.0).collect();
                let mean = |i: usize| q.iter().map(|o| o[i].abs()).sum::<f32>() / q.len().max(1) as f32;
                println!("{p}   salt on the {name} side: {} reversals, heading off by {:.0} deg before and {:.0} after", q.len(), mean(0), mean(1));
            }
        }
    }
}
