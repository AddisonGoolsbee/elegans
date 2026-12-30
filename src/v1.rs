//! The original worm. Units are body lengths and seconds.
use crate::rng::Mt;
use std::f64::consts::TAU;

const SEGS: usize = 16;
const JOINTS: usize = SEGS - 1;
const SEG: f64 = 1.0 / SEGS as f64;
pub const DT: f64 = 0.04;
const LAG: usize = 5;
const DRAG_ALONG: f64 = 1.0;
const DRAG_ACROSS: f64 = 20.0;
const BEND_MAX: f64 = 0.55;
const MUSCLE_TAU: f64 = 0.15;
const RATE_MAX: f64 = 2.0;
const COST: f64 = 0.15;
pub const N: usize = 10;
const INPUTS: usize = 3;
const SMELL_LENGTH: f64 = 1.5;
const ADAPT_TAU: f64 = 0.6;
const GAIN: f64 = 12.0;
const REACH: f64 = 0.12;
pub const PARAMS: usize = N * N + N * INPUTS + 3 * N;
pub const MINUTE: usize = 1500;

#[derive(Clone, Copy)]
pub struct Setup {
    pub steps: usize,
    pub smell: bool,
    pub kill: Option<usize>,
    pub stop_at_first: bool,
}

impl Default for Setup {
    fn default() -> Self {
        Self { steps: MINUTE, smell: true, kill: None, stop_at_first: false }
    }
}

pub struct Outcome {
    pub fitness: f64,
    pub foods: u32,
    pub first: f64,
}

pub fn episode(p: &[f64], seed: u32, set: Setup, mut path: impl FnMut(usize, [f64; 3])) -> Outcome {
    let (w, rest) = p.split_at(N * N);
    let (u, rest) = rest.split_at(N * INPUTS);
    let (bias, rest) = rest.split_at(N);
    let (log_tau, out) = rest.split_at(N);
    let tau: Vec<f64> = log_tau.iter().map(|t| (t.exp() * 0.4).clamp(0.08, 6.0)).collect();

    let mut rng = Mt::new(seed);
    let mut x = [0.0; N];
    let mut r = [0.0; N];
    let mut bend = [0.0; JOINTS * LAG + 1];
    let (mut hx, mut hy) = (0.0, 0.0);
    let mut th = rng.uniform() * TAU;
    let drop = |rng: &mut Mt, hx: f64, hy: f64| {
        let a = rng.uniform() * TAU;
        let d = 1.5 + 1.5 * rng.uniform();
        (hx + d * a.cos(), hy + d * a.sin(), d)
    };
    let (mut fx, mut fy, mut start) = drop(&mut rng, hx, hy);
    let mut best = start;
    let mut slow = -start / SMELL_LENGTH;
    let (mut foods, mut first) = (0, set.steps as f64 * DT);
    let (mut fitness, mut effort) = (0.0, 0.0);

    for k in 0..set.steps {
        let log_smell = -(hx - fx).hypot(hy - fy) / SMELL_LENGTH;
        let s = if set.smell { GAIN * (log_smell - slow) } else { 0.0 };
        slow += DT / ADAPT_TAU * (log_smell - slow);
        let input = [s.clamp(0.0, 3.0), (-s).clamp(0.0, 3.0), bend[0] / BEND_MAX];
        for i in 0..N {
            r[i] = if set.kill == Some(i) { 0.0 } else { (x[i] + bias[i]).tanh() };
        }
        let mut m = 0.0;
        for i in 0..N {
            let mut z = 0.0;
            for j in 0..INPUTS {
                z += u[i * INPUTS + j] * input[j];
            }
            for j in 0..N {
                z += w[i * N + j] * r[j];
            }
            x[i] += DT / tau[i] * (z - x[i]);
            m += out[i] * r[i];
        }
        let rate = ((BEND_MAX * m.tanh() - bend[0]) / MUSCLE_TAU).clamp(-RATE_MAX, RATE_MAX);
        effort += rate * rate / set.steps as f64;
        let head = bend[0] + DT * rate;
        bend.copy_within(0..JOINTS * LAG, 1);
        bend[0] = head;

        let v = body_velocity(hx, hy, th, &bend);
        hx += DT * v[0];
        hy += DT * v[1];
        th += DT * v[2];
        path(k, [hx, hy, th]);

        let dist = (hx - fx).hypot(hy - fy);
        fitness -= 0.15 / set.steps as f64 * (dist / start).min(3.0);
        if dist < REACH {
            foods += 1;
            if foods == 1 {
                first = (k + 1) as f64 * DT;
            }
            fitness += 1.0;
            if set.stop_at_first {
                break;
            }
            (fx, fy, start) = drop(&mut rng, hx, hy);
            best = start;
            slow = -start / SMELL_LENGTH;
        } else {
            best = best.min(dist);
        }
    }
    fitness += 1.0 - best / start - COST * effort * (set.steps as f64 * DT / 60.0);
    Outcome { fitness, foods, first }
}

fn body_velocity(hx: f64, hy: f64, th: f64, bend: &[f64]) -> [f64; 3] {
    let (mut a, mut om) = (th, 0.0);
    let (mut qx, mut qy, mut ux, mut uy) = (hx, hy, 0.0, 0.0);
    let mut m = [0.0; 6];
    let mut f = [0.0; 3];
    let spin = DRAG_ACROSS * SEG * SEG / 12.0;
    for i in 0..SEGS {
        if i > 0 {
            let j = (i - 1) * LAG;
            a -= bend[j];
            om -= (bend[j] - bend[j + 1]) / DT;
        }
        let (s, c) = a.sin_cos();
        let (gx, gy) = (-(qy - 0.5 * SEG * s - hy), qx - 0.5 * SEG * c - hx);
        let (vx, vy) = (ux + 0.5 * SEG * s * om, uy - 0.5 * SEG * c * om);
        qx -= SEG * c;
        qy -= SEG * s;
        ux += SEG * s * om;
        uy -= SEG * c * om;
        let k = DRAG_ACROSS - DRAG_ALONG;
        let (xx, xy, yy) = (DRAG_ACROSS - k * c * c, -k * c * s, DRAG_ACROSS - k * s * s);
        let (kx, ky) = (xx * gx + xy * gy, xy * gx + yy * gy);
        let (sx, sy) = (xx * vx + xy * vy, xy * vx + yy * vy);
        m[0] += xx;
        m[1] += xy;
        m[2] += kx;
        m[3] += yy;
        m[4] += ky;
        m[5] += gx * kx + gy * ky + spin;
        f[0] -= sx;
        f[1] -= sy;
        f[2] -= gx * sx + gy * sy + spin * om;
    }
    let [p, q, u, v, k, l] = m;
    let [e, g, h] = f;
    let det = p * (v * l - k * k) - q * (q * l - k * u) + u * (q * k - v * u);
    [
        (e * (v * l - k * k) - q * (g * l - k * h) + u * (g * k - v * h)) / det,
        (p * (g * l - k * h) - e * (q * l - k * u) + u * (q * h - g * u)) / det,
        (p * (v * h - g * k) - q * (q * h - g * u) + e * (q * k - v * u)) / det,
    ]
}

#[cfg(not(target_arch = "wasm32"))]
pub mod lab {
    use super::*;
    use crate::cma::Cma;
    use rayon::prelude::*;
    use serde::{Deserialize, Serialize};

    #[derive(Serialize, Deserialize)]
    pub struct Model {
        pub gens: Vec<usize>,
        pub genomes: Vec<Vec<f64>>,
    }

    pub fn dishes() -> Vec<u32> {
        let first = (3_000_000_000u64 % (1 << 31)) as u32;
        (first..first + 400).collect()
    }

    pub fn foods_per_minute(p: &[f64], seeds: &[u32], set: Setup) -> f64 {
        let n: u32 = seeds.par_iter().map(|&s| episode(p, s, set, |_, _| ()).foods).sum();
        n as f64 / seeds.len() as f64
    }

    pub fn train(seed: u32, gens: usize) -> Model {
        const LAMBDA: usize = 96;
        const DISHES: usize = 12;
        let mut rng = Mt::new(seed);
        let start: Vec<f64> = (0..PARAMS).map(|_| 0.3 * rng.normal()).collect();
        let mut cma = Cma::new(start, 0.5, LAMBDA);
        let mut model = Model { gens: vec![0], genomes: vec![cma.mean()] };
        for g in 1..=gens {
            let pop = cma.ask(&mut rng);
            let seeds: Vec<u32> = (0..DISHES).map(|_| rng.next_u32() >> 1).collect();
            let runs: Vec<(f64, f64)> = pop
                .par_iter()
                .map(|p| {
                    let (mut fit, mut foods) = (0.0, 0.0);
                    for &s in &seeds {
                        let o = episode(p, s, Setup::default(), |_, _| ());
                        fit += o.fitness / DISHES as f64;
                        foods += o.foods as f64 / DISHES as f64;
                    }
                    let size = p.iter().map(|v| v * v).sum::<f64>() / PARAMS as f64;
                    (fit - 2e-4 * size, foods)
                })
                .collect();
            cma.tell(&runs.iter().map(|r| r.0).collect::<Vec<_>>());
            if g % 25 == 0 || g == gens {
                let mean = runs.iter().map(|r| r.1).sum::<f64>() / LAMBDA as f64;
                println!("gen {g:4}  {mean:.2} foods a minute");
                model.gens.push(g);
                model.genomes.push(cma.mean());
            }
        }
        model
    }
}
