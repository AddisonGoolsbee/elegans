use worm::{brain::*, dish::Dish, worm::Worm, evolve::Genome};
fn main() {
    let a = Anatomy::load();
    let g = match std::env::args().nth(1) { Some(p) => Genome::read(&a, p.as_ref()).genes, None => a.start.clone() };
    let b = a.compile(&g);
    let d = Dish::<4, 1>::blank();
    let mut w = Worm::new([0.0; 4], [0.0; 4], [0.0; 4], &d, 1);
    let watch = ["SMDDL","SMDVL","RMDDL","RMDVL","DB2","VB3","DB5","VB8","DA5","VA8","DD3","VD6","AVBL","AVAL"].map(|n| (n, a.neuron(n)));
    println!("joints 1..24 (dorsal +, ventral -), then {:?}", watch.map(|x| x.0));
    for k in 0..2400 {
        w.step(&b, &d);
        if k >= 1200 && k % 25 == 0 {
            let s: String = w.body.curvature.iter().map(|c| { let v = c[0]; let i = (v.abs() / 2.5) as usize; let q = if v > 0.0 { ['.', '+', '*', '#', '@', '@'] } else { ['.', '-', '=', 'o', 'O', 'O'] }; q[i.min(5)] }).collect();
            println!("{:5.2} {s} {:+.2} {}", k as f32 * 0.01, w.body.speed[0], watch.map(|x| format!("{:3.0}", 100.0 * w.mind.fire[x.1][0])).join(" "));
        }
    }
}
