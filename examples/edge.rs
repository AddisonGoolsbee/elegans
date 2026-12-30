//! How long worms shuttle at a patch of repellent in their way, how far each retreat turns them, and
//! how many find salt behind one.
use worm::{brain::Anatomy, evolve::Genome, life::*, worm::Worm};
fn main() {
    let a = Anatomy::load();
    for p in std::env::args().skip(1) {
        let b = a.compile(&Genome::read(&a, p.as_ref()).genes);
        let (mut stay, mut turns, mut tries) = (vec![], vec![], 0);
        for seed in 0..3u32 {
            let mut d = plate_of(false);
            d.repellent[0].x = [4.0; LANES];
            d.repellent[0].y = std::array::from_fn(|l| 0.05 * (l as f32 - 7.5));
            d.repellent[0].tight = [1.0; LANES];
            d.repellent[0].peak = [1.0; LANES];
            let mut w = Worm::new([0.0; LANES], [0.0; LANES], [0.0; LANES], &d, 300 + seed);
            let mut mean = vec![[0.0f32; LANES]; 0];
            let (mut first, mut last, mut run) = ([0; LANES], [0; LANES], [0; LANES]);
            let mut ends = vec![];
            for k in 0..30000 {
                w.step(&b, &d);
                mean.push(std::array::from_fn(|l| w.body.angle.iter().map(|a| a[l]).sum::<f32>() / 25.0));
                for l in 0..LANES {
                    if k > 300 && w.body.speed[l] < -0.05 {
                        run[l] += 1;
                    } else {
                        if run[l] >= 100 {
                            ends.push((l, k - run[l], k));
                            first[l] = if first[l] == 0 { k } else { first[l] };
                            last[l] = k;
                            tries += 1;
                        }
                        run[l] = 0;
                    }
                }
            }
            stay.extend((0..LANES).map(|l| (last[l] - first[l]) as f32 / 100.0));
            let stride = |from: usize, l: usize| (from..from + 182).map(|k| mean[k][l]).sum::<f32>() / 182.0;
            turns.extend(ends.iter().filter(|e| e.1 > 500 && e.2 < 29000).map(|&(l, a, z)| (stride(z + 182, l) - stride(a - 182, l)).to_degrees()));
        }
        stay.sort_by(f32::total_cmp);
        let left = turns.iter().filter(|t| **t > 0.0).count();
        let mut size: Vec<f32> = turns.iter().map(|t| t.abs()).collect();
        size.sort_by(f32::total_cmp);
        let at = |v: &[f32], q: f32| v.get((v.len() as f32 * q) as usize).copied().unwrap_or(f32::NAN);
        println!("{p} at the edge: median {:.0} s, 90% under {:.0} s, {:.1} retreats each. Turns per retreat 25/50/75% {:.0} {:.0} {:.0} deg, {left} of {} to the back side",
            at(&stay, 0.5), at(&stay, 0.9), tries as f32 / 48.0, at(&size, 0.25), at(&size, 0.5), at(&size, 0.75), size.len());
        for (name, peak) in [("clear", 0.0), ("patch halfway", 1.0)] {
            let mut hit = 0;
            for seed in 0..4u32 {
                let mut d = plate_of(false);
                let turn: [f32; LANES] = std::array::from_fn(|l| 0.1 * (l as f32 - 7.5));
                d.salt[0].x = [5.0; LANES];
                d.salt[0].tight = [1.0 / (2.0 * 2.5f32.powi(2)); LANES];
                d.salt[0].peak = [60.0; LANES];
                d.repellent[0].x = [2.5; LANES];
                d.repellent[0].tight = [1.0; LANES];
                d.repellent[0].peak = [peak; LANES];
                let mut w = Worm::new([0.0; LANES], [0.0; LANES], turn, &d, 400 + seed);
                let mut near = [f32::MAX; LANES];
                for _ in 0..24000 {
                    w.step(&b, &d);
                    (0..LANES).for_each(|l| near[l] = near[l].min((w.body.head[0][l] - 5.0).hypot(w.body.head[1][l])));
                }
                hit += near.iter().filter(|r| **r < 0.5).count();
            }
            println!("{p} salt, {name}: {hit} of 64 reach it in 4 minutes");
        }
    }
}
