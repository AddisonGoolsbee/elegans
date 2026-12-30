use std::time::Instant;
use worm::{body::*, brain::*, dish::Dish, worm::Worm};
fn run<const L: usize>(b: &Brain) {
    let d = Dish::<L, 1>::blank();
    let mut w = Worm::new([0.0; L], [0.0; L], [0.0; L], &d, 1);
    let n = 400000 / L;
    for _ in 0..n / 2 { w.step(b, &d); }
    let t = Instant::now();
    for _ in 0..n { w.step(b, &d); }
    let per = t.elapsed().as_secs_f64() / n as f64;
    let pull = [[0.1; L]; JOINTS];
    let t = Instant::now();
    for _ in 0..n { w.body.step(&pull, &[[0.2; L]; 24], &d.drag, d.wall, 0.01); }
    let body = t.elapsed().as_secs_f64() / n as f64;
    println!("{L} lanes: {:.2} us per worm-step (body {:.2}), {:.0}x real time per core", per * 1e6 / L as f64, body * 1e6 / L as f64, L as f64 * 0.01 / per);
}
fn main() {
    let a = Anatomy::load();
    let b = a.compile(&a.start);
    run::<16>(&b);
    run::<1>(&b); run::<4>(&b); run::<8>(&b); run::<16>(&b); run::<32>(&b);
}
