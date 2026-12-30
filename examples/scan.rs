//! Finds a crawling start: CMA over a few dozen motor settings, whole classes at a time.
use rayon::prelude::*;
use worm::{brain::Anatomy, cma::Cma, evolve::*, life::*, rng::Mt};

fn main() {
    let a = Anatomy::load();
    let at = a.at;
    let mut knobs: Vec<(String, Vec<usize>, f64, f64)> = vec![];
    for (n, cs) in [("SMD", vec!["SMD"]), ("RMD", vec!["RMD"]), ("SMB", vec!["SMB"]), ("RME", vec!["RME"]), ("B", vec!["DB", "VB"]), ("A", vec!["DA", "VA", "AS"]), ("D", vec!["DD", "VD"])] {
        let ix = |o: usize| cs.iter().map(|x| o + a.class_id(x)).collect::<Vec<_>>();
        knobs.push((format!("hold {n}"), ix(at.hold), 3.0, 2.5));
        knobs.push((format!("tau {n}"), ix(at.tau), 0.5, 0.8));
        knobs.push((format!("muscle {n}"), ix(at.muscle), 0.0, 1.2));
        knobs.push((format!("bias {n}"), ix(at.bias), 0.0, 1.2));
    }
    knobs.push(("dorsal-ventral bias B".into(), vec![at.bias + a.class_id("DB")], 0.0, 0.7));
    knobs.push(("other head muscle".into(), ["SAB", "SIA", "SIB", "SAA", "URA", "IL1", "VC"].iter().map(|c| at.muscle + a.class_id(c)).collect(), -3.0, 1.0));
    for (k, n, m, s) in [(0, "feel B", 6.0, 3.0), (1, "feel A", 3.0, 3.0), (3, "feel SMD", -7.0, 4.0), (4, "feel RMD", -7.0, 4.0), (5, "feel SMB", -2.0, 4.0), (6, "feel RME", 0.0, 4.0)] {
        knobs.push((n.into(), vec![at.feel + k], m, s));
    }
    let build = |v: &[f64]| {
        let mut g = a.start.clone();
        for (k, x) in knobs.iter().zip(v) {
            k.1.iter().for_each(|&i| g[i] = (k.2 + k.3 * x) as f32);
        }
        g[at.bias + a.class_id("DB")] += g[at.bias + a.class_id("VB")];
        g
    };
    let judge = |v: &[f64], seeds: &[u32]| seeds.iter().map(|&s| {
        let q = live(&a.compile(&build(v)), &setup(s), 20.0);
        (q.total(0.0) + 2.0 * q.whole + 0.6 * q.rhythm) as f64
    }).sum::<f64>() / seeds.len() as f64;
    let mut best: Option<(f64, Vec<f64>)> = None;
    for run in 0..6 {
        let mut r = Mt::new(100 + run);
        let mut first: Vec<(f64, Vec<f64>)> = (0..1500).map(|_| (0..knobs.len()).map(|_| r.normal()).collect::<Vec<f64>>()).collect::<Vec<_>>().into_par_iter().map(|v| (judge(&v, &[run]), v)).collect();
        first.sort_by(|x, y| y.0.total_cmp(&x.0));
        let mut c = Cma::new(first[0].1.clone(), 0.3, 48);
        for _ in 0..120 {
            let pop = c.ask(&mut r);
            let s = r.next_u32();
            let f: Vec<f64> = pop.par_iter().map(|v| judge(v, &[s]) - 0.01 * v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64).collect();
            c.tell(&f);
        }
        let m = c.mean();
        let f = judge(&m, &[1, 2, 3, 4]);
        let q = examine(&a, &build(&m), 0..16, 30.0);
        println!("run {run}: random {:.2}, tuned {f:.2}  crawl {:.2} rhythm {:.2} whole {:.2} work {:.2} total {:.2}", first[0].0, q.crawl, q.rhythm, q.whole, q.work, q.total(1.0));
        if best.as_ref().is_none_or(|b| f > b.0) {
            best = Some((f, m));
            Genome { generation: 0, genes: build(&best.as_ref().unwrap().1), history: vec![] }.write(&a, "runs/scan.json".as_ref());
        }
    }
    for (k, x) in knobs.iter().zip(&best.unwrap().1) {
        println!("{:22} {:6.2}", k.0, k.2 + k.3 * x);
    }
}
