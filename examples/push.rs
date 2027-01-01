//! Which neuron kinds change crawling speed when pushed up or down, and what a tail touch does in its lesson next to
//! the same worms left alone.
use rayon::prelude::*;
use worm::{brain::Anatomy, evolve::Genome, life::*, worm::Worm};
fn main() {
    let a = Anatomy::load();
    for path in std::env::args().skip(1) {
        let b = a.compile(&Genome::read(&a, path.as_ref()).genes);
        let run = |cells: &[usize], push: f32| {
            let d = plate_of(false);
            let mut w = Worm::new([0.0; LANES], [0.0; LANES], [0.0; LANES], &d, 77);
            let mut speed = 0.0;
            for k in 0..1700 {
                w.mind.inject = if k >= 1200 { cells.iter().map(|&c| (c, [push; LANES])).collect() } else { vec![] };
                w.step(&b, &d);
                if k >= 1250 {
                    speed += w.body.speed.iter().sum::<f32>() / (450 * LANES) as f32;
                }
            }
            speed
        };
        let base = run(&[], 0.0);
        let mut all: Vec<(f32, String, f32)> = (0..a.classes.len() * 2).into_par_iter().map(|i| {
            let (c, push) = (i / 2, if i % 2 == 0 { 2.0 } else { -2.0 });
            let cells = a.members(&a.classes[c]);
            (run(&cells, push) / base, a.classes[c].clone(), push)
        }).collect();
        all.sort_by(|x, y| y.0.total_cmp(&x.0));
        println!("{path}: crawls at {base:.3}");
        all.iter().take(8).for_each(|(r, c, p)| println!("  {c} {p:+}: {r:.2}x"));
        let parts: Vec<[Vec<f32>; 2]> = (1..48u32).into_par_iter().filter(|s| s % 2 == 1).map(|seed| {
            [true, false].map(|touched| {
                let set = lesson(seed, Lesson::All);
                let mut d = set.dish.clone();
                let mut w = Worm::new([0.0; LANES], [0.0; LANES], set.heading, &d, seed);
                let (mut way, mut on, mut out) = (vec![], vec![], vec![]);
                for k in 0..4000 {
                    (d.drip, d.salt_base) = (set.drip(k), set.salt(k));
                    let poke = set.touch(k);
                    on.push(poke[1]);
                    w.poke = if touched { poke } else { [[0.0; LANES]; 2] };
                    w.step(&b, &d);
                    way.push(w.body.speed);
                }
                for l in (0..LANES).filter(|&l| set.task(l) == Task::Rear) {
                    for k in (200..3800).filter(|&k| on[k][l] > 0.0 && on[k - 1][l] == 0.0) {
                        let far = |a: usize, b: usize| way[a..b].iter().map(|v| v[l]).sum::<f32>() * 0.01;
                        out.extend([far(k - 120, k), far(k + 50, k + 170)]);
                    }
                }
                out
            })
        }).collect();
        for t in 0..2 {
            let v: Vec<f32> = parts.iter().flat_map(|p| p[t].clone()).collect();
            let n = (v.len() / 2).max(1) as f32;
            let mean = |o: usize| v.iter().skip(o).step_by(2).sum::<f32>() / n;
            println!("  {} touches, {}: {:.3} mm before, {:.3} after", n, ["felt", "not felt"][t], mean(0), mean(1));
        }
    }
}
