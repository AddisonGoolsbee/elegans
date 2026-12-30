use worm::{brain::Anatomy, evolve::Genome, lab::class_members, life::*, worm::Worm};
fn main() {
    let a = Anatomy::load();
    for p in std::env::args().skip(1) {
        let b = a.compile(&Genome::read(&a, p.as_ref()).genes);
        let d = plate_of(false);
        let mut w = Worm::new([0.0; LANES], [0.0; LANES], [0.0; LANES], &d, 1);
        let mut v: Vec<Vec<f32>> = vec![];
        let cells: Vec<(String, usize)> = ["ALM", "AVM", "PLM"].iter().flat_map(|c| class_members(&a, c).into_iter().map(|i| (a.neurons[i].name.clone(), i)).collect::<Vec<_>>()).collect();
        for k in 0..3000 { w.step(&b, &d); if k > 1500 { v.push(cells.iter().map(|c| w.mind.fire[c.1][0]).collect()) } }
        for (j, c) in cells.iter().enumerate() {
            let m = v.iter().map(|x| x[j]).sum::<f32>() / v.len() as f32;
            let (lo, hi) = v.iter().fold((9.0f32, -9.0f32), |q, x| (q.0.min(x[j]), q.1.max(x[j])));
            println!("{} releases {m:.2} at rest, from {lo:.2} to {hi:.2}", c.0);
        }
    }
}
