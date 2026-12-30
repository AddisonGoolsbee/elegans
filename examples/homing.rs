//! Where worms go around each reversal near salt: direction of travel against the salt, and distance.
use worm::{brain::Anatomy, evolve::Genome, life::*, worm::Worm};
const STRIDE: usize = 182;
fn main() {
    let a = Anatomy::load();
    for p in std::env::args().skip(1) {
        let b = a.compile(&Genome::read(&a, p.as_ref()).genes);
        for sigma in [1.5f32, 2.5] {
            let mut rows: Vec<(f32, Vec<[f32; 2]>)> = vec![];
            let mut turns = vec![];
            for seed in 0..4u32 {
                let mut d = plate_of(false);
                let salt = 1.3 * sigma;
                d.salt[0].x = [salt; LANES];
                d.salt[0].tight = [1.0 / (2.0 * sigma * sigma); LANES];
                d.salt[0].peak = [60.0; LANES];
                let mut w = Worm::new([0.0; LANES], [0.0; LANES], std::array::from_fn(|l| 0.2 * (l as f32 - 7.5)), &d, 600 + seed);
                let mut at = vec![];
                for _ in 0..24000 {
                    w.step(&b, &d);
                    let v = &w.body;
                    at.push(std::array::from_fn::<[f32; 3], LANES, _>(|l| [v.center[0][l], v.center[1][l], v.speed[l]]));
                }
                for l in 0..LANES {
                    let (mut k, mut ended) = (1000, 0);
                    while k < 23000 {
                        let start = k;
                        while k < 23000 && at[k][l][2] < 0.0 { k += 1 }
                        if k - start > 50 && start - ended > 400 {
                            let go = |i: usize, j: usize| (at[j][l][1] - at[i][l][1]).atan2(at[j][l][0] - at[i][l][0]);
                            let off = |i: usize, j: usize| {
                                let to = (-at[i][l][1]).atan2(salt - at[i][l][0]);
                                let x = go(i, j) - to;
                                x.sin().atan2(x.cos()).to_degrees()
                            };
                            let gone = |i: usize| (at[i][l][0] - salt).hypot(at[i][l][1]);
                            let mut row = vec![[off(start - STRIDE, start).abs(), gone(start)]];
                            row.extend([0usize, 100, 200, 300, 400, 500].map(|t| [off(k + t, k + t + STRIDE).abs(), gone(k + t)]));
                            let x = go(k + 200, k + 200 + STRIDE) - go(start - STRIDE, start);
                            turns.push(x.sin().atan2(x.cos()).to_degrees());
                            rows.push(((k - start) as f32 * 0.01, row));
                        }
                        if k > start { ended = k }
                        k += 1;
                    }
                }
            }
            let n = rows.len() as f32;
            println!("{p} drop {sigma}: {n} reversals, mean {:.1} s", rows.iter().map(|r| r.0).sum::<f32>() / n);
            for (i, name) in ["before", "0 s after", "1 s", "2 s", "3 s", "4 s", "5 s"].iter().enumerate() {
                let m = |j: usize| rows.iter().map(|r| r.1[i][j]).sum::<f32>() / n;
                println!("  {name:9} off by {:4.0} deg, {:.2} mm away", m(0), m(1));
            }
            turns.sort_by(f32::total_cmp);
            let q = |x: usize| turns[turns.len() * x / 100];
            println!("  change of direction 10/50/90%: {:.0} {:.0} {:.0}", q(10), q(50), q(90));
        }
    }
}
