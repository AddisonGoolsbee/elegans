use rayon::prelude::*;
use worm::{brain::Anatomy, evolve::*, life::*, rng::Mt};
fn main() {
    let a = Anatomy::load();
    let c = |n: &str| a.class_id(n);
    let at = a.at;
    let mut knobs: Vec<(String, Vec<usize>, f32, f32)> = vec![];
    for (n, cs) in [("SMD", vec!["SMD"]), ("RMD", vec!["RMD"]), ("B", vec!["DB", "VB"]), ("A", vec!["DA", "VA"]), ("D", vec!["DD", "VD"])] {
        let ix = |o: usize| cs.iter().map(|x| o + c(x)).collect::<Vec<_>>();
        knobs.push((format!("hold {n}"), ix(at.hold), 0.0, 8.0));
        knobs.push((format!("tau {n}"), ix(at.tau), -1.0, 2.0));
        knobs.push((format!("muscle {n}"), ix(at.muscle), -2.0, 2.0));
        knobs.push((format!("bias {n}"), ix(at.bias), -2.0, 2.0));
    }
    for (k, n, lo, hi) in [(0, "feel B", 0.0, 10.0), (1, "feel A", 0.0, 10.0), (3, "feel SMD", -14.0, 0.0), (4, "feel RMD", -14.0, 0.0)] {
        knobs.push((n.into(), vec![at.feel + k], lo, hi));
    }
    let set = setup(5);
    let mut all: Vec<(f32, Vec<f32>)> = (0..6000u32).into_par_iter().map(|s| {
        let mut r = Mt::new(s);
        let mut g = a.start.clone();
        let v: Vec<f32> = knobs.iter().map(|k| k.2 + (k.3 - k.2) * r.uniform() as f32).collect();
        for (k, x) in knobs.iter().zip(&v) { k.1.iter().for_each(|&i| g[i] = *x); }
        (live(&a.compile(&g), &set, 16.0).crawl, v)
    }).collect();
    all.sort_by(|x, y| y.0.total_cmp(&x.0));
    println!("top {:?}", all.iter().take(12).map(|x| x.0).collect::<Vec<_>>());
    for (i, k) in knobs.iter().enumerate() {
        println!("{:12} {}", k.0, all.iter().take(8).map(|x| format!("{:6.2}", x.1[i])).collect::<String>());
    }
    let mut g = a.start.clone();
    for (k, x) in knobs.iter().zip(&all[0].1) { k.1.iter().for_each(|&i| g[i] = *x); }
    Genome { generation: 0, genes: g, history: vec![] }.write(&a, "runs/scan.json".as_ref());
}
