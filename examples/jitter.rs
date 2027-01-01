//! How much the exam's shortfall moves when every gene is nudged too little to matter.
use worm::{brain::Anatomy, evolve::Genome, exam::exam, rng::Mt};

fn main() {
    let a = Anatomy::load();
    let nudge: f32 = std::env::args().nth(1).unwrap().parse().unwrap();
    for path in std::env::args().skip(2) {
        let g = Genome::read(&a, path.as_ref()).genes;
        for paper in [10, 1] {
            let v: Vec<f32> = (0..8).map(|s| {
                let mut r = Mt::new(s);
                let near: Vec<f32> = g.iter().zip(&a.scale).map(|(x, k)| x + if s == 0 { 0.0 } else { nudge * k * r.normal() as f32 }).collect();
                exam(&a, &near, paper).shortfall()
            }).collect();
            let m = v[1..].iter().sum::<f32>() / 7.0;
            println!("{path} paper {paper}: as is {:.2}, nudged {m:.2} ± {:.2}  {:.2?}", v[0], (v[1..].iter().map(|x| (x - m).powi(2)).sum::<f32>() / 6.0).sqrt(), &v[1..]);
        }
    }
}
