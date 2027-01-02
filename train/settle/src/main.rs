//! Lets a worm crawl a blank dish for 20 s as `examples/atlas.rs` does, and prints its genes, their limits and
//! the senses it holds for the pokes, as JSON. Pass a worm file, or `start`.
use worm::{brain::{Anatomy, SENSES}, dish::Dish, evolve::Genome, worm::Worm};

const L: usize = 16;

fn main() {
    let arg = std::env::args().nth(1).expect("worm file or start");
    let a = Anatomy::load();
    let genes = if arg == "start" { a.start.clone() } else { Genome::read(&a, arg.as_ref()).genes };
    let b = a.compile(&genes);
    let dish = Dish::<L, 1>::blank();
    let mut w = Worm::new([0.0; L], [0.0; L], [0.0; L], &dish, 1);
    (0..2000).for_each(|_| w.step(&b, &dish));
    let senses: Vec<f32> = (0..SENSES).map(|s| w.senses[s].iter().sum::<f32>() / L as f32).collect();
    let sections: Vec<(&str, usize, usize)> = a.sections().into_iter().map(|(n, r)| (n, r.start, r.end)).collect();
    let out = serde_json::json!({
        "wiring": a.wiring(),
        "genes": genes,
        "senses": senses,
        "limits": a.limits(),
        "sections": sections,
    });
    println!("{out}");
}
