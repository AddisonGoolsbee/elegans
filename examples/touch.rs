//! Wires touch into a working forward/backward switch. Aims for what calcium imaging shows:
//! AVB on and AVA off while going forward, the reverse after a head touch, then back.
use rayon::prelude::*;
use worm::{body::*, brain::*, cma::Cma, evolve::*, life::*, rng::Mt, worm::Worm};

const FRONT: std::ops::Range<usize> = 0..7;
const BACK: std::ops::Range<usize> = 7..12;

#[derive(Default, Debug)]
struct Run {
    /// AVA side and AVB activity, speed and wave: at rest, after a head touch, recovered.
    back_cells: [f32; 3],
    fore_cells: [f32; 3],
    speed: [f32; 3],
    wave: [f32; 3],
    /// Speed gained from a tail touch.
    spurt: f32,
}

fn trial(a: &Anatomy, g: &[f32], seed: u32) -> Run {
    let b = a.compile(g);
    let agar = plate_of(false);
    let mut w = Worm::new([0.0; LANES], [0.0; LANES], [0.0; LANES], &agar, seed);
    let mut r = Mt::new(seed ^ 0x5eed);
    let poke: [i32; LANES] = std::array::from_fn(|_| 800 + (r.uniform() * 700.0) as i32);
    let ids = |c: &[&str]| c.iter().flat_map(|c| worm::lab::class_members(a, c)).collect::<Vec<_>>();
    let (rev, fwd) = (ids(&["AVA", "AVD", "AVE"]), ids(&["AVB"]));
    let mut out = Run::default();
    let mut waves = [Wave::<LANES>::new(); 3];
    let mut n = [0.0f32; 3];
    let mut tail = [(0.0f32, 0.0f32); 2];
    for k in 0..2400i32 {
        let on: [f32; LANES] = std::array::from_fn(|l| if (0..50).contains(&(k - poke[l])) { 1.0 } else { 0.0 });
        w.poke[0] = std::array::from_fn(|l| if FRONT.contains(&l) { on[l] } else { 0.0 });
        w.poke[1] = std::array::from_fn(|l| if BACK.contains(&l) { on[l] } else { 0.0 });
        let before = w.body.curvature;
        w.step(&b, &agar);
        let mut seen = [[0.0f32; LANES]; 3];
        for l in 0..LANES {
            let since = k - poke[l];
            if BACK.contains(&l) {
                let e = match since {
                    -350..0 => &mut tail[0],
                    50..400 => &mut tail[1],
                    _ => continue,
                };
                *e = (e.0 + w.body.speed[l], e.1 + 1.0);
                continue;
            }
            let touched = FRONT.contains(&l);
            let phase = match since {
                _ if k < 400 => continue,
                i32::MIN..0 => 0,
                40..360 if touched => 1,
                600.. if touched => 2,
                _ if !touched => 0,
                _ => continue,
            };
            seen[phase][l] = 1.0;
            n[phase] += 1.0;
            out.speed[phase] += w.body.speed[l];
            out.back_cells[phase] += rev.iter().map(|&i| w.mind.fire[i][l]).sum::<f32>() / rev.len() as f32;
            out.fore_cells[phase] += fwd.iter().map(|&i| w.mind.fire[i][l]).sum::<f32>() / fwd.len() as f32;
        }
        for p in 0..3 {
            let then = w.body.curvature.map(|c| c);
            let mut was = then;
            let mut now = then;
            for j in 0..JOINTS {
                for l in 0..LANES {
                    was[j][l] = before[j][l] * seen[p][l];
                    now[j][l] = then[j][l] * seen[p][l];
                }
            }
            waves[p].watch(&was, &now, 1.0);
        }
    }
    for p in 0..3 {
        out.speed[p] /= n[p];
        out.back_cells[p] /= n[p];
        out.fore_cells[p] /= n[p];
        let used = |l: usize| if p == 0 { !BACK.contains(&l) } else { FRONT.contains(&l) };
        let ls: Vec<usize> = (0..LANES).filter(|&l| used(l)).collect();
        out.wave[p] = ls.iter().map(|&l| waves[p].overall(l)).sum::<f32>() / ls.len() as f32;
    }
    out.spurt = tail[1].0 / tail[1].1 - tail[0].0 / tail[0].1;
    out
}

fn score(r: &Run) -> f64 {
    let want = [0.08, 0.92, 0.08];
    let mut s = 0.0;
    for p in 0..3 {
        s -= if p == 1 { 2.0 } else { 1.0 } * ((r.back_cells[p] - want[p]).abs() + (r.fore_cells[p] - 1.0 + want[p]).abs());
        let way = if p == 1 { -1.0 } else { 1.0 };
        s += 1.5 * (way * r.speed[p] / 0.2).clamp(-1.0, 1.0) + (2.0 * way * r.wave[p]).clamp(-1.0, 1.0);
    }
    (s + (r.spurt / 0.08).clamp(-0.5, 1.0)) as f64
}

fn main() {
    let a = Anatomy::load();
    let base = Genome::read(&a, std::env::args().nth(1).unwrap().as_ref());
    let at = a.at;
    let cells = ["ALM", "AVM", "PLM", "AVD", "AVE", "AVA", "AVB", "PVC", "RIM", "AIB"];
    let mut knobs: Vec<(String, Vec<usize>, f64, f64)> = vec![];
    let guess = |x: &str, y: &str| match (x, y) {
        ("ALM" | "AVM", "AVD" | "AVE") => 2.0,
        ("ALM" | "AVM", "PVC" | "AVB") => -2.0,
        ("PLM", "PVC") => 2.0,
        ("PLM", "AVD" | "AVA") => -2.0,
        ("RIM" | "AIB", "AVB") => -1.0,
        _ => 0.0,
    };
    for x in cells {
        for y in cells {
            let g = a.link_genes(x, y);
            if !g.is_empty() {
                knobs.push((format!("{x}>{y}"), g, guess(x, y), 1.0));
            }
            let g = a.gap_genes(x, y);
            if x <= y && !g.is_empty() {
                let touch = matches!((x, y), ("AVD", "AVM") | ("PLM", "PVC"));
                knobs.push((format!("{x}={y}"), g, if touch { 2.0 } else { 0.0 }, 1.0));
            }
        }
        let bias = match x { "AVA" | "AVD" | "AVE" => -3.0, "AVB" => 2.0, "ALM" | "AVM" | "PLM" => -2.0, _ => 0.0 };
        knobs.push((format!("bias {x}"), vec![at.bias + a.class_id(x)], bias, 1.5));
        knobs.push((format!("hold {x}"), vec![at.hold + a.class_id(x)], if x == "AVA" { 3.0 } else { 0.0 }, 1.5));
        knobs.push((format!("tau {x}"), vec![at.tau + a.class_id(x)], 0.0, 0.7));
        knobs.push((format!("fatigue {x}"), vec![at.fatigue + a.class_id(x)], 1.0, 1.5));
        knobs.push((format!("rest {x}"), vec![at.rest + a.class_id(x)], 0.8, 0.7));
    }
    for (s, n) in [(11, "head touch gain"), (12, "tail touch gain")] {
        knobs.push((n.into(), vec![at.sense + s], 0.7, 0.4));
    }
    for (n, cs) in [("A", ["DA", "VA"]), ("B", ["DB", "VB"])] {
        for (o, p) in [(at.bias, "bias"), (at.hold, "hold"), (at.muscle, "muscle"), (at.tau, "tau"), (at.fatigue, "fatigue"), (at.rest, "rest")] {
            for c in cs {
                let i = o + a.class_id(c);
                knobs.push((format!("{p} {n} {c}"), vec![i], base.genes[i] as f64, 0.4));
            }
        }
    }
    for k in 0..7 {
        knobs.push((format!("feel {k}"), vec![at.feel + k], base.genes[at.feel + k] as f64, 2.5));
    }
    for (x, y) in [("AVB", "VB"), ("AVB", "DB"), ("AVA", "VA"), ("AVA", "DA")] {
        let g = a.gap_genes(x, y);
        let now = base.genes[g[0]] as f64;
        knobs.push((format!("{x}={y}"), g, now, 0.6));
    }
    for k in a.amine_genes("tyramine") {
        knobs.push((format!("tyramine {k}"), vec![k], 1.0, 1.0));
    }
    let resume = std::env::args().nth(3).is_some();
    if resume {
        knobs.iter_mut().for_each(|k| k.2 = base.genes[k.1[0]] as f64);
        // RIM follows AVA and silences AVB, by synapse and by tyramine (Pirri et al. 2009).
        for (name, v) in [
            ("AVA=RIM", 2.5), ("RIM>AVB", -5.0), ("AVM>AVB", -5.0), ("AVM>PVC", -5.0), ("ALM>PVC", -4.0),
            ("bias RIM", -2.0), ("hold RIM", 2.0), ("tau RIM", 0.0), ("fatigue RIM", 0.0), ("bias AVB", 5.0), ("AVA=PVC", -3.0),
        ] {
            let k = knobs.iter_mut().find(|k| k.0 == name).unwrap_or_else(|| panic!("no knob {name}"));
            k.2 = v;
            k.3 = k.3.max(1.5);
        }
        let first = a.amine_genes("tyramine")[0];
        knobs.iter_mut().filter(|k| k.1 == [first]).for_each(|k| k.2 = 2.5);
    }
    println!("{} knobs", knobs.len());
    let build = |v: &[f64]| {
        let mut g = base.genes.clone();
        for (k, x) in knobs.iter().zip(v) {
            k.1.iter().for_each(|&i| g[i] = (k.2 + k.3 * x) as f32);
        }
        g
    };
    let judge = |v: &[f64], s: u32| score(&trial(&a, &build(v), s));
    let first_seed: u32 = std::env::args().nth(2).map_or(40, |x| x.parse().unwrap());
    let mut best = f64::MIN;
    for run in 0..4 {
        let mut r = Mt::new(first_seed + run);
        let picks: Vec<Vec<f64>> = (0..if resume { 60 } else { 2500 }).map(|_| (0..knobs.len()).map(|_| r.normal()).collect()).collect();
        let mut first: Vec<(f64, Vec<f64>)> = picks.into_par_iter().map(|v| (judge(&v, run), v)).collect();
        first.sort_by(|x, y| y.0.total_cmp(&x.0));
        let mut c = if resume { Cma::new(vec![0.0; knobs.len()], 0.35, 64) } else { Cma::new(first[0].1.clone(), 0.4, 48) };
        for _ in 0..if resume { 700 } else { 600 } {
            let pop = c.ask(&mut r);
            let s = r.next_u32();
            let f: Vec<f64> = pop.par_iter().map(|v| judge(v, s) - 0.01 * v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64).collect();
            c.tell(&f);
        }
        let m = c.mean();
        let g = build(&m);
        let t = trial(&a, &g, 77);
        let f = (0..4).map(|s| judge(&m, 70 + s)).sum::<f64>() / 4.0;
        println!("run {run}: random {:.2}, tuned {f:.2}  {t:.2?}", first[0].0);
        if f > best {
            best = f;
            Genome { generation: 0, genes: g, history: vec![] }.write(&a, "runs/touch.json".as_ref());
        }
    }
}
