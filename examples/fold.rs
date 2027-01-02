//! Moves the steady part of what amines do into the neurons' own biases: `fold worm.json OUT_PREFIX SHARE...`
use worm::{brain::{Anatomy, POOLS}, dish::Dish, evolve::Genome, exam::exam, worm::Worm};

const L: usize = 16;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let a = Anatomy::load();
    let g = Genome::read(&a, args[0].as_ref());
    let (b, dish) = (a.compile(&g.genes), Dish::<L, 1>::blank());
    let mut w = Worm::new([0.0; L], [0.0; L], [0.0; L], &dish, 1);
    (0..2000).for_each(|_| w.step(&b, &dish));
    let mut level = vec![0.0f32; POOLS];
    for _ in 0..2000 {
        w.step(&b, &dish);
        level.iter_mut().zip(&w.mind.chemical).for_each(|(s, c)| *s += c.iter().sum::<f32>() / L as f32 / 2000.0);
    }
    println!("{level:.2?}");
    for s in &args[2..] {
        let h = Genome { genes: a.fold_amines(&g.genes, &level, s.parse().unwrap()), generation: g.generation, history: vec![] };
        let e = exam(&a, &h.genes, 1);
        println!("{s:>5}: {:.1} short {}", e.shortfall(), e.skills().iter().map(|(n, v)| format!("  {n} {:.0}%", 100.0 * v)).collect::<String>());
        h.write(&a, format!("{}-{s}.json", args[1]).as_ref());
    }
}
