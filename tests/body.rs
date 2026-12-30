use std::f32::consts::TAU;
use worm::body::*;

fn drive(drag: Drag, hz: f32, waves: f32, dt: f32, seconds: f32) -> (f32, f32) {
    let mut b = Body::<4>::new([0.0; 4], [0.0; 4], [0.3; 4]);
    let d = [[drag.along; 4], [drag.across; 4]];
    let (mut dist, mut peak) = (0.0, 0.0f32);
    for k in 0..(seconds / dt) as usize {
        let t = k as f32 * dt;
        let pull = std::array::from_fn(|i| [0.7 * (TAU * (hz * t - waves * (i + 1) as f32 * LINK)).sin(); 4]);
        b.step(&pull, &pull.map(|p| p.map(|x| 0.5 * x.abs())), &d, 1e6, dt);
        if t > 2.0 {
            dist += b.speed[1] * dt;
            peak = peak.max(b.curvature[12][1].abs());
        }
    }
    (dist / (seconds - 2.0), peak)
}

#[test]
fn a_head_to_tail_wave_crawls_forward_at_worm_speed() {
    let (v, k) = drive(AGAR, 0.36, 1.5, 0.01, 20.0);
    println!("agar {v} mm/s, peak curvature {k}");
    assert!((0.1..0.35).contains(&v), "{v}");
    let (back, _) = drive(AGAR, 0.36, -1.5, 0.01, 20.0);
    assert!((back + v).abs() < 0.1 * v, "{back} vs {v}");
}

#[test]
fn time_step_is_small_enough() {
    let (a, _) = drive(AGAR, 0.36, 1.5, 0.01, 20.0);
    let (b, _) = drive(AGAR, 0.36, 1.5, 0.001, 20.0);
    println!("{a} {b}");
    assert!((a - b).abs() < 0.03 * b, "{a} vs {b}");
    for dt in [0.01, 0.005, 0.002, 0.001, 0.0005] { println!("water dt {dt}: {:?}", drive(WATER, 1.8, 0.7, dt, 20.0)); }
    let (a, _) = drive(WATER, 1.8, 0.7, 0.01, 20.0);
    let (b, _) = drive(WATER, 1.8, 0.7, 0.001, 20.0);
    println!("water {a} {b}");
    assert!((a - b).abs() < 0.1 * b, "water {a} vs {b}");
}

#[test]
fn a_relaxed_body_straightens_and_stays_put() {
    let mut b = Body::<1>::new([0.0], [0.0], [0.0]);
    for i in 0..LINKS {
        b.angle[i] = [0.2 * i as f32];
    }
    let d = [[AGAR.along], [AGAR.across]];
    for _ in 0..6000 {
        b.step(&[[0.0]; JOINTS], &[[0.0]; JOINTS], &d, 1e6, 0.01);
    }
    let bend = b.curvature.iter().map(|c| c[0].abs()).fold(0.0, f32::max);
    assert!(bend < 0.5, "{bend}");
    assert!(b.speed[0].abs() < 1e-3);
}

#[test]
fn the_wall_holds() {
    let mut b = Body::<1>::new([1.0], [0.0], [0.0]);
    let d = [[AGAR.along], [AGAR.across]];
    let mut far = 0.0f32;
    for k in 0..6000 {
        let t = k as f32 * 0.01;
        let pull = std::array::from_fn(|i| [0.7 * (TAU * (0.4 * t - 1.5 * i as f32 * LINK)).sin()]);
        b.step(&pull, &pull.map(|p| p.map(|x| 0.5 * x.abs())), &d, 2.0, 0.01);
        far = far.max(b.head[0][0].hypot(b.head[1][0]));
    }
    println!("furthest {far}");
    assert!(far > 1.9 && far < 2.0 + RADIUS);
}

#[test]
fn a_curled_body_does_not_pass_through_itself() {
    let mut b = Body::<1>::new([0.0], [0.0], [0.0]);
    let d = [[AGAR.along], [AGAR.across]];
    let mut closest = f32::MAX;
    for _ in 0..3000 {
        b.step(&[[0.7]; JOINTS], &[[0.35]; JOINTS], &d, 1e6, 0.01);
        let [mut x, mut y] = [b.head[0][0], b.head[1][0]];
        let mut p = vec![];
        for i in 0..LINKS {
            p.push((x, y));
            x -= LINK * b.cos[i][0];
            y -= LINK * b.sin[i][0];
        }
        for i in 0..LINKS {
            for j in i + 6..LINKS {
                closest = closest.min((p[i].0 - p[j].0).hypot(p[i].1 - p[j].1));
            }
        }
    }
    println!("closest {closest}");
    assert!(closest > 1.4 * RADIUS, "{closest}");
}
