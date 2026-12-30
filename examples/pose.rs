//! Fixed bend and swing at each joint while AVB or AVA is switched on.
use worm::{body::*, brain::*, evolve::Genome, life::*, worm::Worm};
fn main() {
    let a = Anatomy::load();
    let b = a.compile(&Genome::read(&a, std::env::args().nth(1).unwrap().as_ref()).genes);
    let agar = plate_of(false);
    for (name, s) in [("AVB on", 6.0), ("AVA on", -6.0)] {
        let mut w = Worm::new([0.0; LANES], [0.0; LANES], [0.0; LANES], &agar, 5);
        for (n, k) in [("AVBL", 1.0), ("AVBR", 1.0), ("AVAL", -1.0), ("AVAR", -1.0), ("AVDL", -1.0), ("AVDR", -1.0), ("AVEL", -1.0), ("AVER", -1.0)] {
            w.mind.inject.push((a.neuron(n), [s * k; LANES]));
        }
        let (mut m, mut v) = ([0.0f32; JOINTS], [0.0f32; JOINTS]);
        for k in 0..4000 {
            w.step(&b, &agar);
            if k >= 1000 {
                for j in 0..JOINTS {
                    for l in 0..LANES {
                        let c = w.body.curvature[j][l] / (3000 * LANES) as f32;
                        m[j] += c;
                        v[j] += c * w.body.curvature[j][l];
                    }
                }
            }
        }
        println!("{name}\n  fixed {}\n  swing {}", m.map(|x| format!("{x:4.0}")).join(""), (0..JOINTS).map(|j| format!("{:4.0}", (v[j] - m[j] * m[j]).max(0.0).sqrt())).collect::<String>());
    }
}
