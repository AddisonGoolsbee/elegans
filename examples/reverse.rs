//! Finds a worm that backs up when its head is touched: CMA over the command circuit.
use rayon::prelude::*;
use worm::{brain::Anatomy, cma::Cma, evolve::*, life::*, rng::Mt};

fn main() {
    let first_seed: u32 = std::env::args().nth(2).map_or(300, |x| x.parse().unwrap());
    let a = Anatomy::load();
    let base = Genome::read(&a, std::env::args().nth(1).unwrap().as_ref());
    let at = a.at;
    let mut knobs: Vec<(String, Vec<usize>, f64)> = vec![];
    for (x, y) in [("ALM", "AVD"), ("AVM", "AVD"), ("ALM", "PVC"), ("AVM", "PVC"), ("AVM", "AVB"), ("ALM", "AVE"), ("PLM", "AVD"), ("PLM", "AVA"),
        ("AVD", "AVA"), ("AVE", "AVA"), ("PVC", "AVB"), ("PVC", "AVA"), ("AVB", "AVA"), ("AVA", "AVB"), ("AVA", "PVC"), ("RIM", "AVB"), ("RIM", "AVA"),
        ("AIB", "RIM"), ("AVA", "DA"), ("AVA", "VA"), ("AVA", "AS"), ("AVD", "DA"), ("VA", "VB"), ("VB", "VA"), ("DB", "DA"), ("DA", "DB")] {
        let g = a.link_genes(x, y);
        if !g.is_empty() {
            knobs.push((format!("{x}>{y}"), g, 1.5));
        }
    }
    for (x, y) in [("AVA", "VA"), ("AVA", "DA"), ("AVB", "VB"), ("AVB", "DB"), ("AVA", "AVD"), ("AVD", "AVM"), ("AVA", "PVC"), ("PVC", "VA"), ("PVC", "DA"), ("VA", "VB"), ("AVA", "RIM")] {
        knobs.push((format!("{x}={y}"), a.gap_genes(x, y), 1.0));
    }
    for c in ["AVA", "AVB", "AVD", "AVE", "PVC", "RIM"] {
        knobs.push((format!("bias {c}"), vec![at.bias + a.class_id(c)], 1.5));
        knobs.push((format!("hold {c}"), vec![at.hold + a.class_id(c)], 2.0));
        knobs.push((format!("tau {c}"), vec![at.tau + a.class_id(c)], 0.7));
    }
    for (n, cs) in [("A", vec!["DA", "VA"]), ("B", vec!["DB", "VB"]), ("AS", vec!["AS"])] {
        for (o, name, s) in [(at.bias, "bias", 1.5), (at.hold, "hold", 1.5), (at.tau, "tau", 0.5), (at.muscle, "muscle", 0.7)] {
            knobs.push((format!("{name} {n}"), cs.iter().map(|c| o + a.class_id(c)).collect(), s));
        }
    }
    for k in 0..3 {
        knobs.push((format!("feel {k}"), vec![at.feel + k], 8.0));
    }
    for (k, x) in ["SMD", "RMD", "RME"].iter().enumerate() {
        knobs.push((format!("feel {x}"), vec![at.feel + 3 + k + (k / 2)], 3.0));
        knobs.push((format!("bias {x}"), vec![at.bias + a.class_id(x)], 0.7));
        knobs.push((format!("muscle {x}"), vec![at.muscle + a.class_id(x)], 0.5));
    }
    for (x, y) in [("RIM", "SMD"), ("RIM", "RMD"), ("AVA", "SMD"), ("AVE", "RMD"), ("PVC", "AVD"), ("AVD", "PVC"), ("PLM", "PVC")] {
        let g: Vec<usize> = a.link_genes(x, y);
        if !g.is_empty() {
            knobs.push((format!("{x}>{y}"), g, 1.0));
        }
    }
    knobs.push(("tail touch gain".into(), vec![at.sense + 12], 1.0));
    knobs.push(("head touch gain".into(), vec![at.sense + 11], 1.0));
    println!("{} knobs", knobs.len());
    let build = |v: &[f64]| {
        let mut g = base.genes.clone();
        for (k, x) in knobs.iter().zip(v) {
            k.1.iter().for_each(|&i| g[i] += (k.2 * x) as f32);
        }
        g
    };
    let judge = |v: &[f64], seeds: &[u32]| seeds.iter().map(|&s| {
        let q = live(&a.compile(&build(v)), &setup(s), 24.0);
        (2.0 * q.crawl + 0.6 * q.rhythm + q.whole + 2.0 * q.front + q.back + q.wander + q.straight) as f64
    }).sum::<f64>() / seeds.len() as f64;
    println!("start {:.2}", judge(&vec![0.0; knobs.len()], &[1, 2, 3, 4]));
    let mut best = f64::MIN;
    for run in 0..5 {
        let mut r = Mt::new(first_seed + run);
        let picks: Vec<Vec<f64>> = (0..2500).map(|_| (0..knobs.len()).map(|_| r.normal()).collect()).collect();
        let mut first: Vec<(f64, Vec<f64>)> = picks.into_par_iter().map(|v| (judge(&v, &[run]), v)).collect();
        first.sort_by(|x, y| y.0.total_cmp(&x.0));
        let mut c = Cma::new(first[0].1.clone(), 0.35, 48);
        for _ in 0..350 {
            let pop = c.ask(&mut r);
            let s = [r.next_u32(), r.next_u32()];
            let f: Vec<f64> = pop.par_iter().with_max_len(1).map(|v| judge(v, &s) - 0.01 * v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64).collect();
            c.tell(&f);
        }
        let m = c.mean();
        let f = judge(&m, &[1, 2, 3, 4]);
        let q = examine(&a, &build(&m), 0..16, 40.0);
        println!("run {run}: random {:.2}, tuned {f:.2}  crawl {:.2} rhythm {:.2} whole {:.2} front {:.2} back {:.2} wander {:.2} straight {:.2} work {:.2} total {:.2}",
            first[0].0, q.crawl, q.rhythm, q.whole, q.front, q.back, q.wander, q.straight, q.work, q.total(1.0));
        if f > best {
            best = f;
            Genome { generation: 0, genes: build(&m), history: vec![] }.write(&a, "runs/reverse.json".as_ref());
        }
    }
}
