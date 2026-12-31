//! How much each class of neuron fires going ahead and backing up, next to brain recordings of real worms
//! (`data/neurons.csv`). Only AVB was ever trained on them.
use worm::{brain::{Anatomy, DT, NEURONS}, evolve::Genome, life::*, worm::Worm};

/// Seconds calcium lags firing by. A guess for the sensor those worms carried.
const LAG: f32 = 1.0;

fn main() {
    let a = Anatomy::load();
    let real: Vec<(String, f32, f32)> = include_str!("../data/neurons.csv").lines().skip(1).map(|r| {
        let v: Vec<&str> = r.split(',').collect();
        (v[0].into(), v[2].parse().unwrap(), v[3].parse().unwrap())
    }).collect();
    for path in std::env::args().skip(1) {
        let b = a.compile(&Genome::read(&a, path.as_ref()).genes);
        let mut diff = vec![0.0f32; NEURONS];
        let mut worms = 0.0;
        for seed in 0..8u32 {
            let set = setup(4_000_000 + seed);
            let mut d = set.dish.clone();
            let mut w = Worm::new([0.0; LANES], [0.0; LANES], set.heading, &d, seed);
            let (mut glow, mut film, mut way) = (vec![[0.0f32; LANES]; NEURONS], vec![], vec![]);
            for k in 0..6000 {
                (d.drip, d.salt_base, w.poke) = (set.drip(k), set.salt(k), set.touch(k));
                w.step(&b, &d);
                for i in 0..NEURONS {
                    (0..LANES).for_each(|l| glow[i][l] += DT / LAG * (w.mind.fire[i][l] - glow[i][l]));
                }
                if k >= 500 && k % 60 == 0 {
                    film.push(glow.clone());
                    way.push(w.body.speed);
                }
            }
            for l in 0..LANES {
                let count = |back: bool| way.iter().filter(|s| if back { s[l] < -0.02 } else { s[l] > 0.02 }).count();
                if count(true) < 5 || count(false) < 5 {
                    continue;
                }
                worms += 1.0;
                for i in 0..NEURONS {
                    let x: Vec<f32> = film.iter().map(|f| f[i][l]).collect();
                    let mut s = x.clone();
                    s.sort_by(f32::total_cmp);
                    let (lo, hi) = (s[s.len() / 50], s[s.len() - 1 - s.len() / 50]);
                    let mean = |back: bool| {
                        x.iter().zip(&way).filter(|(_, s)| if back { s[l] < -0.02 } else { s[l] > 0.02 })
                            .map(|(x, _)| ((x - lo) / (hi - lo)).clamp(0.0, 1.0)).sum::<f32>() / count(back) as f32
                    };
                    diff[i] += mean(false) - mean(true);
                }
            }
        }
        println!("{path}, {worms} worms: how much more each fires ahead than backing up, ours / real");
        let mut pairs = vec![];
        for (class, ahead, back) in &real {
            if !a.classes.contains(class) {
                continue;
            }
            let cells = worm::lab::class_members(&a, class);
            let ours = cells.iter().map(|&i| diff[i] / worms).sum::<f32>() / cells.len() as f32;
            pairs.push((class, ours, ahead - back));
        }
        for class in ["AVB", "RIB", "RID", "AVA", "AVE", "AIB", "RIM"] {
            let p = pairs.iter().find(|p| p.0 == class).unwrap();
            println!("{class:4} {:+.2} / {:+.2}", p.1, p.2);
        }
        pairs.retain(|p| p.0 != "AVB");
        let n = pairs.len() as f32;
        let (mx, my) = (pairs.iter().map(|p| p.1).sum::<f32>() / n, pairs.iter().map(|p| p.2).sum::<f32>() / n);
        let sum = |f: &dyn Fn(f32, f32) -> f32| pairs.iter().map(|p| f(p.1 - mx, p.2 - my)).sum::<f32>();
        println!("correlation over the other {n} classes {:+.2}", sum(&|x, y| x * y) / (sum(&|x, _| x * x) * sum(&|_, y| y * y)).sqrt());
        let strong: Vec<_> = pairs.iter().filter(|p| p.2.abs() > 0.15).collect();
        println!("right direction in {} of the {} that clearly change\n", strong.iter().filter(|p| p.1 * p.2 > 0.0).count(), strong.len());
    }
}
