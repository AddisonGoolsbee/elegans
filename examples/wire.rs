//! Where a tail touch goes: levels of the cells it should reach, with and without it, and what pushing each does to speed.
use worm::{brain::Anatomy, evolve::Genome, life::*, worm::Worm};
fn main() {
    let a = Anatomy::load();
    for path in std::env::args().skip(1) {
        let b = a.compile(&Genome::read(&a, path.as_ref()).genes);
        let run = |touch: f32, cells: &[usize], push: f32| {
            let d = plate_of(false);
            let mut w = Worm::new([0.0; LANES], [0.0; LANES], [0.0; LANES], &d, 77);
            let (mut levels, mut speed) = (vec![0.0f32; a.neurons.len()], 0.0);
            for k in 0..1800 {
                let on = k >= 1500;
                w.poke[1] = [if on { touch } else { 0.0 }; LANES];
                w.mind.inject = if on { cells.iter().map(|&c| (c, [push; LANES])).collect() } else { vec![] };
                w.step(&b, &d);
                if k >= 1600 {
                    speed += w.body.speed.iter().sum::<f32>() / (200 * LANES) as f32;
                    (0..levels.len()).for_each(|i| levels[i] += w.mind.fire[i].iter().sum::<f32>() / (200 * LANES) as f32);
                }
            }
            (levels, speed)
        };
        let of = |class: &str| (0..a.neurons.len()).filter(|&i| a.neurons[i].class == class).collect::<Vec<_>>();
        let (calm, v) = run(0.0, &[], 0.0);
        let (hit, v2) = run(1.0, &[], 0.0);
        println!("{path}: speed {v:.3}, touched {v2:.3}");
        for c in ["PLM", "PVC", "AVD", "AVA", "AVB", "AVE", "RIB", "DB", "VB", "RID", "RIM"] {
            let n = of(c);
            let m = |x: &[f32]| n.iter().map(|&i| x[i]).sum::<f32>() / n.len().max(1) as f32;
            let up = run(0.0, &n, 2.0).1;
            let down = run(0.0, &n, -2.0).1;
            println!("  {c:4} fires {:.2}, touched {:.2}; pushed up: speed {up:.3}, down: {down:.3}", m(&calm), m(&hit));
        }
    }
}
