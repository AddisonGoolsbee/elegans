//! Drop after drop of repellent, soaking in as on the page: how many worms still back up at each.
//! Puts back parts of their state from before the first one, or wipes the plate, to see what stops them.
use rayon::prelude::*;
use worm::{brain::Anatomy, dish::Dish, evolve::Genome, life::LANES, worm::Worm};

const DROPS: usize = 6;
const SEEDS: u32 = 6;

fn main() {
    let a = Anatomy::load();
    let ash = a.members("ASH");
    for path in std::env::args().skip(1) {
        let b = a.compile(&Genome::read(&a, path.as_ref()).genes);
        println!("{path}: share that back up within 9 s of each of {DROPS} drops, at a mean strongest taste");
        for (place, gap) in [("ahead", 1000), ("ahead", 2000), ("middle", 1000), ("middle", 2000)] {
            for reset in ["as it is", "fatigue reset", "ASH fatigue reset", "chemicals reset", "levels reset", "plate wiped"] {
                let rows: Vec<[[f32; 2]; DROPS]> = (0..SEEDS).into_par_iter().map(|seed| {
                    let mut d = Dish::<LANES, DROPS>::blank();
                    let heading = std::array::from_fn(|l| l as f32);
                    let mut w = Worm::new([0.0; LANES], [0.0; LANES], heading, &d, 700 + seed);
                    (0..2000).for_each(|_| w.step(&b, &d));
                    let calm = w.mind.clone();
                    std::array::from_fn(|i| {
                        match reset {
                            "fatigue reset" => w.mind.tired = calm.tired.clone(),
                            "ASH fatigue reset" => ash.iter().for_each(|&i| w.mind.tired[i] = calm.tired[i]),
                            "chemicals reset" => w.mind.chemical = calm.chemical,
                            "levels reset" => (w.mind.level, w.mind.fire) = (calm.level, calm.fire),
                            "plate wiped" => d = Dish::blank(),
                            _ => {}
                        }
                        let p = w.body.head;
                        let mid = w.body.center;
                        for l in 0..LANES {
                            let (x, y) = (p[0][l] - mid[0][l], p[1][l] - mid[1][l]);
                            let on = if place == "ahead" { 1.2 / x.hypot(y) } else { -1.0 };
                            (d.repellent[i].x[l], d.repellent[i].y[l]) = (p[0][l] + on * x, p[1][l] + on * y);
                        }
                        let (mut back, mut most) = ([0u32; LANES], [0.0f32; LANES]);
                        for k in 0..gap {
                            for (j, r) in d.repellent.iter_mut().enumerate().take(i + 1) {
                                if reset == "plate wiped" && j < i { continue }
                                let wide = 0.49 + 3e-3 * ((i - j) * gap + k) as f32 * 0.01;
                                (r.peak, r.tight) = ([0.49 / wide; LANES], [0.5 / wide; LANES]);
                            }
                            w.step(&b, &d);
                            let taste = d.repellent_at(&w.body.head[0], &w.body.head[1]);
                            for l in 0..LANES {
                                back[l] += (k < 900 && w.body.speed[l] < -0.05) as u32;
                                most[l] = most[l].max(taste[l]);
                            }
                        }
                        [back.iter().filter(|&&x| x > 50).count() as f32, most.iter().sum::<f32>()].map(|x| x / LANES as f32)
                    })
                }).collect();
                let row: Vec<String> = (0..DROPS).map(|i| {
                    let m = |j: usize| rows.iter().map(|r| r[i][j]).sum::<f32>() / SEEDS as f32;
                    format!("{:3.0}% {:.2}", 100.0 * m(0), m(1))
                }).collect();
                println!("{place:>7} {:2} s {reset:>18}   {}", gap / 100, row.join("   "));
            }
        }
    }
}
