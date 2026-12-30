//! Follows a touch through the brain: how much each class changes after a poke.
use worm::{brain::*, evolve::Genome, life::*, worm::Worm};

fn main() {
    let a = Anatomy::load();
    let g = Genome::read(&a, std::env::args().nth(1).unwrap().as_ref());
    let side: usize = std::env::args().nth(2).map_or(0, |x| x.parse().unwrap());
    let b = a.compile(&g.genes);
    let agar = plate_of(false);
    let mut change = vec![0.0f32; NEURONS];
    let mut before = vec![0.0f32; NEURONS];
    let mut speed = [0.0f32; 2];
    for s in 0..20 {
        for poked in [0.0, 1.0] {
            let mut w = Worm::new([0.0; LANES], [0.0; LANES], [0.0; LANES], &agar, s);
            for k in 0..1800 {
                w.poke[side] = [if (1500..1550).contains(&k) { poked } else { 0.0 }; LANES];
                w.step(&b, &agar);
                if k >= 1520 && k < 1600 {
                    for i in 0..NEURONS {
                        let f = w.mind.fire[i].iter().sum::<f32>() / (LANES * 80 * 20) as f32;
                        if poked == 0.0 { before[i] += f } else { change[i] += f }
                    }
                }
                if k >= 1550 {
                    speed[poked as usize] += w.body.speed.iter().sum::<f32>() / (LANES * 250 * 20) as f32;
                }
            }
        }
    }
    println!("speed after: untouched {:.3}, touched {:.3}", speed[0], speed[1]);
    let mut v: Vec<(String, f32, f32)> = vec![];
    for c in ["ALM", "AVM", "PLM", "PVM", "FLP", "OLQ", "AVD", "AVE", "AVA", "AVB", "PVC", "RIM", "AIB", "DA", "VA", "DB", "VB"] {
        let ix = worm::lab::class_members(&a, c);
        let m = |x: &[f32]| ix.iter().map(|&i| x[i]).sum::<f32>() / ix.len() as f32;
        v.push((c.into(), m(&before), m(&change)));
    }
    v.iter().for_each(|x| println!("{:4} {:.2} -> {:.2}  {:+.3}", x.0, x.1, x.2, x.2 - x.1));
}
