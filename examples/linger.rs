//! How a worm keeps to salt over four minutes, minute by minute, and what sets it off there.
use worm::{brain::{Anatomy, DT}, evolve::Genome, life::*, worm::Worm};
fn main() {
    let a = Anatomy::load();
    for path in std::env::args().skip(1) {
        let b = a.compile(&Genome::read(&a, path.as_ref()).genes);
        println!("{path}\n{:>8} {:>6} {:>8} {:>12} {:>12} {:>14} {:>12}", "grip", "min", "mm off", "reversals/min", "secs each", "turn, deg", "salt, mM");
        for grip in [1.0, 4.0] {
            let mut rows = [[0.0f32; 6]; 4];
            for s in 0..4 {
                let mut d = plate_of(false);
                (d.salt[0].x, d.salt[0].peak, d.salt[0].tight) = ([5.0; LANES], [60.0; LANES], [0.5 / 6.25; LANES]);
                d.drag.iter_mut().flatten().for_each(|x| *x *= grip);
                let mut w = Worm::new([0.0; LANES], [0.0; LANES], std::array::from_fn(|l| 0.1 * (l as f32 - 7.5)), &d, 400 + s);
                let (mut since, mut from) = ([0u32; LANES], [0.0f32; LANES]);
                for k in 0..24000 {
                    w.step(&b, &d);
                    let m = k / 6000;
                    let taste = d.salt_at(&w.body.head[0], &w.body.head[1]);
                    for l in 0..LANES {
                        let face = w.body.angle.iter().map(|a| a[l]).sum::<f32>() / 25.0;
                        rows[m][0] += (w.body.head[0][l] - 5.0).hypot(w.body.head[1][l]) / (6000 * 4 * LANES) as f32;
                        rows[m][4] += taste[l] / (6000 * 4 * LANES) as f32;
                        if w.body.speed[l] < -0.02 {
                            if since[l] == 0 { from[l] = face }
                            since[l] += 1;
                        } else if since[l] > 0 {
                            if since[l] > 50 {
                                rows[m][1] += 1.0;
                                rows[m][2] += since[l] as f32 * DT;
                                rows[m][3] += (face - from[l]).abs().to_degrees();
                            }
                            since[l] = 0;
                        }
                    }
                }
            }
            for (m, r) in rows.iter().enumerate() {
                println!("{grip:>8} {:>6} {:>8.2} {:>12.1} {:>12.1} {:>14.0} {:>12.0}", m + 1, r[0], r[1] / (4 * LANES) as f32, r[2] / r[1].max(1.0), r[3] / r[1].max(1.0), r[4]);
            }
        }
    }
}
