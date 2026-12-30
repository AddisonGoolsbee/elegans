//! Finds motor settings where switching on AVB drives the worm forward and AVA drives it back,
//! as light does in real worms.
use rayon::prelude::*;
use std::f32::consts::TAU;
use worm::{body::*, brain::*, cma::Cma, evolve::*, life::*, rng::Mt, worm::Worm};

const HALF: usize = LANES / 2;

/// Everything below comes in pairs: driven forward, driven backward.
#[derive(Default, Debug)]
struct Drive {
    speed: [f32; 2],
    strides: [f32; 2],
    /// Wave direction in the front, middle and rear, 1 is a clean wave the right way.
    wave: [[f32; PARTS]; 2],
    /// Bending of the least active region.
    whole: [f32; 2],
    fault: f32,
    work: f32,
}

fn drive(a: &Anatomy, g: &[f32], seed: u32) -> Drive {
    let b = a.compile(g);
    let agar = plate_of(false);
    let mut w = Worm::new([0.0; LANES], [0.0; LANES], [0.0; LANES], &agar, seed);
    let on = |sign: f32| std::array::from_fn(|l| if l < HALF { sign } else { -sign } * 6.0);
    for (n, s) in [("AVBL", 1.0), ("AVBR", 1.0), ("AVAL", -1.0), ("AVAR", -1.0), ("AVDL", -1.0), ("AVDR", -1.0), ("AVEL", -1.0), ("AVER", -1.0)] {
        w.mind.inject.push((a.neuron(n), on(s)));
    }
    let (from, to) = (400, 2400);
    let n = (to - from) as f32;
    let mut out = Drive::default();
    let mut wave = Wave::<LANES>::new();
    let mut lean = [0.0f32; LANES];
    let mut bent = [false; LANES];
    let mut sum = [[0.0f32; LANES]; JOINTS];
    let mut sum2 = [[0.0f32; LANES]; JOINTS];
    let mut turned = [0.0f32; LANES];
    let mut last = [f32::NAN; LANES];
    let stiff = joint_stiffness();
    for k in 0..to {
        let before = w.body.curvature;
        w.step(&b, &agar);
        if k < from {
            continue;
        }
        wave.watch(&before, &w.body.curvature, 1.0);
        let pull = w.mind.pull();
        for l in 0..LANES {
            let way = l / HALF;
            out.speed[way] += w.body.speed[l] * if way == 0 { 1.0 } else { -1.0 } / (n * HALF as f32);
            lean[l] += DT / 3.0 * (w.body.curvature[12][l] - lean[l]);
            let c = w.body.curvature[12][l] - lean[l];
            if !bent[l] && c > 1.0 {
                bent[l] = true;
                out.strides[way] += 1.0 / (n * DT * HALF as f32);
            } else if c < -1.0 {
                bent[l] = false;
            }
            let x: f32 = w.body.cos.iter().map(|c| c[l]).sum();
            let y: f32 = w.body.sin.iter().map(|c| c[l]).sum();
            let f = y.atan2(x);
            if !last[l].is_nan() {
                turned[l] += (f - last[l] + 1.5 * TAU).rem_euclid(TAU) - 0.5 * TAU;
            }
            last[l] = f;
            for j in 0..JOINTS {
                let c = w.body.curvature[j][l];
                sum[j][l] += c / n;
                sum2[j][l] += c * c / n;
                out.work += (stiff[j] * LINK * LINK * MAX_CURVATURE * pull[j][l] * (c - before[j][l])).max(0.0) / (n * DT * LANES as f32);
            }
        }
    }
    let mut fixed = 0.0;
    for l in 0..LANES {
        let sd = |j: usize| (sum2[j][l] - sum[j][l] * sum[j][l]).max(0.0).sqrt();
        let least = (0..6).map(|r| (0..4).map(|k| sd(4 * r + k)).sum::<f32>() / 4.0).fold(f32::MAX, f32::min);
        out.whole[l / HALF] += (least / 5.0).min(1.0) / HALF as f32;
        fixed += (0..JOINTS).map(|j| sum[j][l].abs()).sum::<f32>() / 5.0 / (JOINTS * LANES) as f32;
        for p in 0..PARTS {
            out.wave[l / HALF][p] += wave.way(p, l) * if l < HALF { 1.0 } else { -1.0 } / HALF as f32;
        }
    }
    let loops = turned.iter().map(|t| (t.abs() / TAU * 60.0 / (n * DT) - 0.3).clamp(0.0, 1.0)).sum::<f32>() / LANES as f32;
    out.fault = loops + 2.0 * fixed;
    out
}

fn score(d: &Drive) -> f64 {
    let side = |i: usize| {
        let w = d.wave[i];
        2.0 * (d.speed[i] / 0.22).clamp(-1.0, 1.0) - 0.6 * ((d.strides[i].max(0.03) / 0.31).ln().abs().min(2.0))
            + d.whole[i]
            + w.iter().sum::<f32>() / PARTS as f32
            + w.iter().fold(1.0, |a: f32, b| a.min(*b))
    };
    let (f, r) = (side(0), side(1));
    (f.min(r) + 0.3 * f.max(r) - d.fault - 0.08 * d.work) as f64
}

fn main() {
    let a = Anatomy::load();
    let at = a.at;
    let mut knobs: Vec<(String, Vec<usize>, f64, f64)> = vec![];
    for (n, cs) in [("SMD", vec!["SMD"]), ("RMD", vec!["RMD"]), ("SMB", vec!["SMB"]), ("RME", vec!["RME"]), ("B", vec!["DB", "VB"]), ("A", vec!["DA", "VA"]), ("AS", vec!["AS"]), ("D", vec!["DD", "VD"])] {
        let ix = |o: usize| cs.iter().map(|x| o + a.class_id(x)).collect::<Vec<_>>();
        knobs.push((format!("hold {n}"), ix(at.hold), 3.0, 2.0));
        knobs.push((format!("tau {n}"), ix(at.tau), 0.7, 0.8));
        knobs.push((format!("muscle {n}"), ix(at.muscle), 0.0, 1.2));
        knobs.push((format!("bias {n}"), ix(at.bias), -0.5, 1.2));
        if n != "D" {
            knobs.push((format!("fatigue {n}"), ix(at.fatigue), 4.0, 4.0));
            knobs.push((format!("rest {n}"), ix(at.rest), 0.3, 0.7));
        }
    }
    for c in ["DB", "DA"] {
        knobs.push((format!("dorsal shift {c}"), vec![at.bias + a.class_id(c)], 0.0, 0.7));
    }
    knobs.push(("other head muscle".into(), ["SAB", "SIA", "SIB", "SAA", "URA", "IL1", "VC"].iter().map(|c| at.muscle + a.class_id(c)).collect(), -3.0, 1.0));
    for (k, n, m, s) in [(0, "feel B", 10.0, 6.0), (1, "feel A", 10.0, 6.0), (2, "feel AS", 2.0, 5.0), (3, "feel SMD", -12.0, 8.0), (4, "feel RMD", -8.0, 6.0), (5, "feel SMB", -3.0, 5.0), (6, "feel RME", 0.0, 4.0)] {
        knobs.push((n.into(), vec![at.feel + k], m, s));
    }
    for (x, y) in [("AVB", "VB"), ("AVB", "DB"), ("AVA", "VA"), ("AVA", "DA"), ("AVA", "RIM"), ("PVC", "VA"), ("PVC", "DA"), ("VA", "VB"), ("AS", "VA"), ("AVA", "AS"), ("VB", "VB"), ("DB", "DB")] {
        knobs.push((format!("{x}={y}"), a.gap_genes(x, y), 1.0, 1.0));
    }
    for (x, y) in [("AVA", "DA"), ("AVA", "VA"), ("AVA", "AS"), ("PVC", "DB"), ("PVC", "VB"), ("VB", "VA"), ("VA", "VB"), ("DB", "DA"), ("DB", "AS"), ("VA", "AS"), ("RIM", "RMD"), ("RIM", "SMD")] {
        let g = a.link_genes(x, y);
        if !g.is_empty() {
            knobs.push((format!("{x}>{y}"), g, 0.0, 1.3));
        }
    }
    let base = std::env::args().nth(2).map(|p| Genome::read(&a, p.as_ref()));
    if let Some(b) = &base {
        for k in &mut knobs {
            // The last class in a group is the ventral one, which has no dorsal shift added.
            k.2 = b.genes[*k.1.last().unwrap()] as f64;
            if k.0.starts_with("dorsal") {
                let ventral = if k.0.ends_with("DB") { "VB" } else { "VA" };
                k.2 -= b.genes[at.bias + a.class_id(ventral)] as f64;
            }
        }
    }
    println!("{} knobs", knobs.len());
    let build = |v: &[f64]| {
        let mut g = base.as_ref().map_or_else(|| a.start.clone(), |b| b.genes.clone());
        for (k, x) in knobs.iter().zip(v) {
            for &i in &k.1 {
                if k.0.starts_with("dorsal") { g[i] += (k.2 + k.3 * x) as f32 } else { g[i] = (k.2 + k.3 * x) as f32 }
            }
        }
        g
    };
    let judge = |v: &[f64], s: u32| score(&drive(&a, &build(v), s));
    println!("start {:.2}", judge(&vec![0.0; knobs.len()], 70));
    let mut best = f64::MIN;
    let first_seed: u32 = std::env::args().nth(1).map_or(500, |x| x.parse().unwrap());
    for run in 0..3 {
        let mut r = Mt::new(first_seed + run);
        let picks: Vec<Vec<f64>> = (0..if base.is_some() { 48 } else { 2500 }).map(|_| (0..knobs.len()).map(|_| r.normal()).collect()).collect();
        let mut first: Vec<(f64, Vec<f64>)> = picks.into_par_iter().map(|v| (judge(&v, run), v)).collect();
        first.sort_by(|x, y| y.0.total_cmp(&x.0));
        let mut c = if base.is_some() { Cma::new(vec![0.0; knobs.len()], 0.25, 64) } else { Cma::new(first[0].1.clone(), 0.4, 48) };
        for _ in 0..600 {
            let pop = c.ask(&mut r);
            let s = r.next_u32();
            let f: Vec<f64> = pop.par_iter().map(|v| judge(v, s) - 0.01 * v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64).collect();
            c.tell(&f);
        }
        let m = c.mean();
        let g = build(&m);
        let d = drive(&a, &g, 77);
        let f = (0..4).map(|s| judge(&m, 70 + s)).sum::<f64>() / 4.0;
        println!("run {run}: random {:.2}, tuned {f:.2}  {d:.2?}", first[0].0);
        if f > best {
            best = f;
            Genome { generation: 0, genes: g, history: vec![] }.write(&a, "runs/switch.json".as_ref());
        }
    }
}
