//! Can the body make the crawl measured in real worms, and what must the muscles do for it?
use std::f32::consts::TAU;
use worm::body::*;
const AMP: [f32; JOINTS] = [5.7, 7.5, 7.4, 7.2, 6.9, 6.3, 5.8, 5.5, 5.2, 5.0, 4.7, 4.7, 4.8, 4.9, 4.8, 4.7, 4.5, 4.5, 4.5, 4.4, 4.4, 4.2, 3.9, 3.7];
const PHASE: [f32; JOINTS] = [4.35, 3.97, 3.45, 3.02, 2.58, 2.21, 1.82, 1.45, 1.09, 0.76, 0.43, 0.0, -0.46, -0.89, -1.35, -1.78, -2.15, -2.54, -2.96, -3.39, -3.84, -4.21, -4.66, -4.86];
fn main() {
    let hz = 0.55f32;
    let goal: Vec<[f32; 2]> = (0..JOINTS).map(|j| [1.414 * AMP[j] * PHASE[j].cos(), 1.414 * AMP[j] * PHASE[j].sin()]).collect();
    let mut p = vec![[0.0f32; 2]; JOINTS];
    for tone in [0.2f32, 0.5] {
        for round in 0..200 {
            let mut b = Body::<1>::new([0.0], [0.0], [0.0]);
            let mut got = vec![[0.0f32; 2]; JOINTS];
            let dt = 0.01;
            let (settle, n) = (400, (4.0 / hz / dt).round() as usize);
            let (mut from, mut top) = ([0.0; 2], 0.0f32);
            for k in 0..settle + n {
                let a = TAU * hz * k as f32 * dt;
                let pull = std::array::from_fn(|j| [(p[j][0] * a.cos() - p[j][1] * a.sin()).clamp(-1.0, 1.0)]);
                if k == settle { from = [b.center[0][0], b.center[1][0]]; }
                b.step(&pull, &[[tone]; JOINTS], &[[AGAR.along], [AGAR.across]], 1e9, dt);
                if k >= settle {
                    for j in 0..JOINTS {
                        top = top.max(pull[j][0].abs());
                        got[j][0] += b.curvature[j][0] * (a + TAU * hz * dt).cos() * 2.0 / n as f32;
                        got[j][1] -= b.curvature[j][0] * (a + TAU * hz * dt).sin() * 2.0 / n as f32;
                    }
                }
            }
            let miss: f32 = (0..JOINTS).map(|j| (0..2).map(|i| (goal[j][i] - got[j][i]).powi(2)).sum::<f32>()).sum::<f32>();
            let all: f32 = goal.iter().flatten().map(|x| x * x).sum();
            if round % 40 == 0 || round == 199 {
                let v = (b.center[0][0] - from[0]).hypot(b.center[1][0] - from[1]) / (n as f32 * dt);
                println!("tone {tone} round {round}: miss {:.3}  speed {v:.3}  strongest pull {top:.2}", (miss / all).sqrt());
            }
            if round < 199 { for j in 0..JOINTS { for i in 0..2 { p[j][i] += 0.3 * (goal[j][i] - got[j][i]) / MAX_CURVATURE; } } }
        }
        println!("muscle size  {:?}", p.iter().map(|q| (q[0].hypot(q[1]) * 100.0).round() / 100.0).collect::<Vec<_>>());
        let lead: Vec<f32> = (0..JOINTS).map(|j| { let d = p[j][1].atan2(p[j][0]) - PHASE[j]; ((d + 3.0 * TAU + 0.5 * TAU).rem_euclid(TAU) - 0.5 * TAU).to_degrees().round() }).collect();
        println!("muscle lead in degrees {lead:?}");
    }
}
