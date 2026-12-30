//! Repellent on the nose, the tail or both for 20 s: mean speed in each stretch, and whether a worm
//! that backs into a wide patch gets out.
use worm::{brain::Anatomy, evolve::Genome, life::*, worm::Worm};
fn main() {
    let a = Anatomy::load();
    for p in std::env::args().skip(1) {
        let b = a.compile(&Genome::read(&a, p.as_ref()).genes);
        for (name, nose, tail) in [("nose", 0.7, 0.0), ("tail", 0.0, 0.7), ("nose then both", 0.7, 0.7)] {
            let mut d = plate_of(false);
            let mut w = Worm::new([0.0; LANES], [0.0; LANES], [0.0; LANES], &d, 4);
            let mut speed = [0.0f32; 8];
            for k in 0..4000 {
                d.drip = [[if k >= 1000 { nose } else { 0.0 }; LANES], [if k >= 1400 { tail } else { 0.0 }; LANES]];
                w.step(&b, &d);
                speed[k / 500] += w.body.speed.iter().sum::<f32>() / 16.0 / 500.0;
            }
            println!("{p} {name:15} mm/s every 5 s from 0: {}", speed.map(|s| format!("{s:6.2}")).concat());
        }
        let mut d = plate_of(false);
        d.repellent[0].tight = [1.0 / (2.0 * 1.5f32.powi(2)); LANES];
        d.repellent[0].peak = [1.0; LANES];
        // Nose just inside the edge, heading out to in at every angle.
        let turn: [f32; LANES] = std::array::from_fn(|l| std::f32::consts::TAU * l as f32 / LANES as f32);
        d.repellent[0].x = [2.0; LANES];
        let mut w = Worm::new([0.0; LANES], [0.0; LANES], turn, &d, 5);
        let mut inside = [0.0f32; LANES];
        for k in 0..12000 {
            w.step(&b, &d);
            let now = d.repellent_at(&w.body.head[0], &w.body.head[1]);
            for l in 0..LANES {
                inside[l] += if k >= 1000 && now[l] > 0.3 { 0.01 } else { 0.0 };
            }
        }
        println!("{p} seconds of 110 with the nose in a wide patch: {}", inside.map(|s| format!("{s:4.0}")).concat());
    }
}
