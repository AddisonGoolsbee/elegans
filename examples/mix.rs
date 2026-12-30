//! Brains partway between two: mix a.json b.json out share...
use worm::brain::Anatomy;
use worm::evolve::Genome;
fn main() {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let a = Anatomy::load();
    let (x, y) = (Genome::read(&a, v[0].as_ref()), Genome::read(&a, v[1].as_ref()));
    for s in &v[3..] {
        let t: f32 = s.parse().unwrap();
        let mut g = Genome::read(&a, v[0].as_ref());
        g.genes = x.genes.iter().zip(&y.genes).map(|(p, q)| p + t * (q - p)).collect();
        g.write(&a, format!("{}-{s}.json", v[2]).as_ref());
    }
}
