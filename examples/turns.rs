//! How far a worm turns after repellent, over time, by how strong and how long the drop is and where it lands.
use worm::{body::*, brain::{Anatomy, DT}, evolve::Genome, life::*, worm::Worm};
fn facing(w: &Worm<LANES>, l: usize) -> f32 {
    w.body.angle.iter().map(|a| a[l]).sum::<f32>() / LINKS as f32
}
fn main() {
    let a = Anatomy::load();
    for path in std::env::args().skip(1) {
        let b = a.compile(&Genome::read(&a, path.as_ref()).genes);
        println!("{path}\n{:>32} {:>8} {:>8} {:>30} {:>30}", "", "back up", "secs", "median turn at 2 4 6 8 12 s", "share to one side, at 8 s");
        for (strong, long) in [(1.0, 60), (1.0, 100), (1.0, 150), (0.3, 100), (0.1, 100), (1.0, 500)] {
            for tail in [0.0, 1.0] {
                let marks = [200, 400, 600, 800, 1200];
                let (mut turns, mut secs) = (vec![vec![]; marks.len()], vec![]);
                for s in 0..8u32 {
                    let at = 1500 + 45 * s as usize;
                    let mut d = plate_of(false);
                    let mut w = Worm::new([0.0; LANES], [0.0; LANES], [0.0; LANES], &d, 7000 + s);
                    let (mut before, mut sum, mut back) = ([0.0; LANES], vec![[0.0; LANES]; marks.len()], [0.0; LANES]);
                    for k in 0..at + 1400 {
                        let on = if (at..at + long).contains(&k) { strong } else { 0.0 };
                        d.drip = [[on; LANES], [on * tail; LANES]];
                        w.step(&b, &d);
                        for l in 0..LANES {
                            let f = facing(&w, l) / 182.0;
                            if (at - 182..at).contains(&k) { before[l] += f }
                            for (i, m) in marks.iter().enumerate() {
                                if (at + m..at + m + 182).contains(&k) { sum[i][l] += f }
                            }
                            if (at..at + 1000).contains(&k) && w.body.speed[l] < -0.05 { back[l] += DT }
                        }
                    }
                    for l in 0..LANES {
                        secs.push(back[l]);
                        (0..marks.len()).for_each(|i| turns[i].push((sum[i][l] - before[l]).to_degrees()));
                    }
                }
                let med: Vec<String> = turns.iter().map(|t| {
                    let mut t: Vec<f32> = t.iter().map(|x| x.abs()).collect();
                    t.sort_by(f32::total_cmp);
                    format!("{:.0}", t[t.len() / 2])
                }).collect();
                let n = secs.len() as f32;
                let side = turns[3].iter().filter(|t| **t > 0.0).count() as f32 / n;
                println!("{:>32} {:>7.0}% {:>8.1} {:>30} {:>30.2}", format!("{strong} for {:.1} s, {}", long as f32 * DT, if tail > 0.0 { "all over" } else { "nose" }),
                    100.0 * secs.iter().filter(|s| **s > 0.5).count() as f32 / n, secs.iter().sum::<f32>() / n, med.join(" "), side);
            }
        }
    }
}
