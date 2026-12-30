use worm::{body::*, brain::*, dish::Dish, evolve::Genome, life::*, worm::Worm};
fn main() {
    let a = Anatomy::load();
    let g = Genome::read(std::env::args().nth(1).unwrap().as_ref());
    let b = a.compile(&g.genes);
    let mut w = Worm::new([0.0; 16], [0.0; 16], [0.0; 16], &plate_of(false), 77);
    let d: Dish<16, 1> = plate_of(false);
    let (mut c, mut v, mut work) = (vec![], [0.0f32; 16], [0.0f32; 16]);
    for k in 0..6000 {
        let was = w.body.curvature;
        w.step(&b, &d);
        if k < 1000 { continue; }
        let p = w.mind.pull();
        for i in 0..JOINTS { for l in 0..16 { work[l] += (0.095 * MAX_CURVATURE * p[i][l] * (w.body.curvature[i][l] - was[i][l]) * LINK).max(0.0); } }
        for l in 0..16 { v[l] += w.body.speed[l] / 5000.0; }
        c.push(w.body.curvature);
    }
    let rms = |i: usize, l: usize| (c.iter().map(|x| x[i][l].powi(2)).sum::<f32>() / c.len() as f32).sqrt();
    println!("curvature rms by joint {:?}", (0..JOINTS).step_by(3).map(|i| (rms(i, 0) * 10.0).round() / 10.0).collect::<Vec<_>>());
    let hz = |i: usize, l: usize| { let m = c.iter().map(|x| x[i][l]).sum::<f32>() / c.len() as f32; let (mut n, mut up) = (0, false); for x in &c { let y = x[i][l] - m; if !up && y > 1.0 { up = true; n += 1 } else if up && y < -1.0 { up = false } } n as f32 / 50.0 };
    println!("mean speed {:.3} mm/s  mid-body {:.2} Hz  muscle work {:.3} nJ/s", v.iter().sum::<f32>() / 16.0, (0..16).map(|l| hz(12, l)).sum::<f32>() / 16.0, work.iter().sum::<f32>() / 16.0 / 50.0);
    println!("{:?}", worm::evolve::examine(&a, &g.genes, 1_000_000..1_000_016, 40.0));
}
