//! How far each joint bends, and what bend it holds, crawling forward and in lasting repellent.
use worm::{body::*, brain::Anatomy, evolve::Genome, life::*, worm::Worm};
fn main() {
    let a = Anatomy::load();
    for p in std::env::args().skip(1) {
        let b = a.compile(&Genome::read(&a, p.as_ref()).genes);
        for (name, peak) in [("forward", 0.0), ("backward", 0.7)] {
            let mut d = plate_of(false);
            d.repellent[0].tight = [0.0; LANES];
            d.repellent[0].peak = [peak; LANES];
            let mut w = Worm::new([0.0; LANES], [0.0; LANES], [0.0; LANES], &d, 4);
            let (mut sum, mut square, mut speed) = ([0.0f32; JOINTS], [0.0f32; JOINTS], 0.0);
            let mut from = 0.0;
            for k in 0..5000 {
                w.step(&b, &d);
                if k == 1000 {
                    from = w.body.angle.iter().flatten().sum::<f32>();
                }
                if k >= 1000 {
                    speed += w.body.speed.iter().sum::<f32>() / 16.0 / 4000.0;
                    for j in 0..JOINTS {
                        for l in 0..LANES {
                            let c = w.body.curvature[j][l];
                            sum[j] += c / 64_000.0;
                            square[j] += c * c / 64_000.0;
                        }
                    }
                }
            }
            let turn = (w.body.angle.iter().flatten().sum::<f32>() - from).to_degrees() / (LINKS * LANES) as f32 / 40.0;
            let show = |v: Vec<f32>| v.iter().map(|x| format!("{x:5.1}")).collect::<String>();
            println!("{p} {name}: {speed:.3} mm/s, turns {turn:.1} deg/s");
            println!("  bends {}", show((0..JOINTS).map(|j| (square[j] - sum[j] * sum[j]).max(0.0).sqrt()).collect()));
            println!("  holds {}", show(sum.to_vec()));
        }
    }
}
