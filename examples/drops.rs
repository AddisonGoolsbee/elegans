//! What a worm does around a brief drop of repellent: speed over time, body outlines, and whether it
//! turns back at a patch of repellent in its way. JSON, for looking at.
use worm::{body::*, brain::{Anatomy, DT}, evolve::Genome, life::*, worm::Worm};
fn main() {
    let a = Anatomy::load();
    let b = a.compile(&Genome::read(&a, std::env::args().nth(1).unwrap().as_ref()).genes);
    let (mut speed, mut frames) = (vec![], vec![]);
    let mut d = plate_of(false);
    d.repellent[0].tight = [0.0; LANES];
    let mut w = Worm::new([0.0; LANES], [0.0; LANES], [0.0; LANES], &d, 8);
    for k in 0..4000 {
        d.repellent[0].peak = [if (2000..2100).contains(&k) { 0.7 } else { 0.0 }; LANES];
        w.step(&b, &d);
        if k >= 1700 && k % 10 == 0 {
            speed.push((k as f32 * DT - 20.0, w.body.speed.to_vec()));
        }
        if k >= 1900 && k % 50 == 0 && k < 2700 {
            let (mut x, mut y) = (w.body.head[0][0], w.body.head[1][0]);
            let mut pts = vec![(x, y)];
            for i in 0..LINKS {
                x -= LINK * w.body.cos[i][0];
                y -= LINK * w.body.sin[i][0];
                pts.push((x, y));
            }
            frames.push(pts);
        }
    }
    let mut paths = vec![];
    for peak in [1.0, 0.0] {
        let mut d = plate_of(false);
        d.repellent[0].x = std::array::from_fn(|l| 4.0 + 0.1 * l as f32);
        d.repellent[0].y = std::array::from_fn(|l| 0.1 * (l as f32 - 7.5));
        d.repellent[0].tight = [1.0; LANES];
        d.repellent[0].peak = [peak; LANES];
        let mut w = Worm::new([0.0; LANES], [0.0; LANES], [0.0; LANES], &d, 9);
        let mut p = vec![vec![]; LANES];
        let mut worst = [0.0f32; LANES];
        for k in 0..9000 {
            w.step(&b, &d);
            for l in 0..LANES {
                let r = (w.body.head[0][l] - d.repellent[0].x[l]).hypot(w.body.head[1][l] - d.repellent[0].y[l]);
                worst[l] += DT * (-r * r).exp();
                if k % 20 == 0 {
                    p[l].push((w.body.head[0][l], w.body.head[1][l]));
                }
            }
        }
        eprintln!("patch of strength {peak}: total dose {:.1}", worst.iter().sum::<f32>() / LANES as f32);
        paths.push((d.repellent[0].x.to_vec(), d.repellent[0].y.to_vec(), p));
    }
    println!("{}", serde_json::json!({ "speed": speed, "frames": frames, "paths": paths }));
}
