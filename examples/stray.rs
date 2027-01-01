//! Whether training moved a brain with a purpose: grades of BEFORE and AFTER, next to BEFORE with each gene moved
//! as far as training moved it, but up or down at random.
use worm::{brain::Anatomy, evolve::Genome, exam::exam, rng::Mt};
fn main() {
    let a = Anatomy::load();
    let v: Vec<String> = std::env::args().skip(1).collect();
    let [from, to] = [0, 1].map(|i| Genome::read(&a, v[i].as_ref()).genes);
    let by: Vec<f32> = from.iter().zip(&to).map(|(x, y)| y - x).collect();
    let limits = a.limits();
    let grade = |g: &[f32]| [1, 2].map(|p| format!("{:.1}", exam(&a, g, p).grade())).join(" ");
    let size = (by.iter().zip(&a.scale).map(|(b, s)| (b / s).powi(2)).sum::<f32>() / by.len() as f32).sqrt();
    println!("moved {size:.4} of a gene's scale on average");
    println!("before {}   after {}", grade(&from), grade(&to));
    for share in [0.25, 0.5, 1.0] {
        let part = |sign: &mut dyn FnMut() -> f32| -> Vec<f32> {
            from.iter().zip(&by).zip(&limits).map(|((x, b), l)| (x + share * sign() * b).clamp(l[0], l[1])).collect()
        };
        let random: Vec<String> = (0..3).map(|s| {
            let mut r = Mt::new(s);
            grade(&part(&mut || if r.uniform() < 0.5 { -1.0 } else { 1.0 }))
        }).collect();
        println!("{share} of the way: {}   at random: {}", grade(&part(&mut || 1.0)), random.join(" | "));
    }
}
