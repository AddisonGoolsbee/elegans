//! Body outlines every half second, as JSON, for looking at.
use worm::{brain::Anatomy, body::*, evolve::Genome, life::plate_of, worm::Worm};
fn main() {
    let a = Anatomy::load();
    let mut out = vec![];
    for p in std::env::args().skip(1) {
        let b = a.compile(&Genome::read(&a, p.as_ref()).genes);
        let mut w = Worm::new([0.0; 16], [0.0; 16], [0.0; 16], &plate_of(false), 3);
        let mut frames = vec![];
        for k in 0..2400 {
            w.step(&b, &plate_of(false));
            if k >= 1500 && k % 50 == 0 {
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
        out.push((p, frames));
    }
    println!("{}", serde_json::to_string(&out).unwrap());
}
