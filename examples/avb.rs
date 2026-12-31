//! AVB around the start of backing up, by what caused it: mean output each half second from 2 s before.
use worm::{brain::Anatomy, evolve::Genome, life::*, worm::Worm};

fn main() {
    let a = Anatomy::load();
    for path in std::env::args().skip(1) {
        let b = a.compile(&Genome::read(&a, path.as_ref()).genes);
        println!("{path}");
        for task in ["Fade", "Front", "Drop", "Both", "Tail", "Salt"] {
            let (mut sum, mut n, mut mean) = ([[0.0f32; 2]; 14], 0.0f32, [[0.0f32; 2]; 2]);
            for seed in 0..24u32 {
                let set = setup(4_000_000 + seed);
                let mut d = set.dish.clone();
                let mut w = Worm::new([0.0; LANES], [0.0; LANES], set.heading, &d, seed);
                let mut film = vec![];
                for k in 0..4000 {
                    (d.drip, d.salt_base, w.poke) = (set.drip(k), set.salt(k), set.touch(k));
                    w.step(&b, &d);
                    film.push((w.body.speed, std::array::from_fn::<f32, LANES, _>(|l| b.known[0].iter().map(|&i| w.mind.fire[i][l]).sum::<f32>() / 2.0)));
                }
                for l in (0..LANES).filter(|&l| format!("{:?}", set.task(l)) == task) {
                    for (v, f) in &film[500..] {
                        if v[l].abs() > 0.05 {
                            let m = &mut mean[(v[l] < 0.0) as usize];
                            (m[0], m[1]) = (m[0] + f[l], m[1] + 1.0);
                        }
                    }
                    for k in 700..3500 {
                        if film[k].0[l] < -0.02 && (1..100).all(|j| film[k - j].0[l] > -0.02) {
                            n += 1.0;
                            for (i, s) in sum.iter_mut().enumerate() {
                                let at = k - 200 + 50 * i;
                                s[0] += film[at..at + 50].iter().map(|f| f.1[l]).sum::<f32>() / 50.0;
                                s[1] += film[at..at + 50].iter().map(|f| f.0[l]).sum::<f32>() / 50.0;
                            }
                        }
                    }
                }
            }
            println!("{task:5} {n:3} starts, ahead {:.2} back {:.2} | {}", mean[0][0] / mean[0][1], mean[1][0] / mean[1][1],
                sum.iter().map(|s| format!("{:.2}({:+.1}) ", s[0] / n, s[1] / n)).collect::<String>());
        }
    }
}
