//! How much each class of neuron fires going ahead and backing up, next to brain recordings of real worms.
use worm::{brain::Anatomy, evolve::Genome, lab::{recorded, untaught}, life::KNOWN};

fn main() {
    let a = Anatomy::load();
    for path in std::env::args().skip(1) {
        let all = recorded(&a, &Genome::read(&a, path.as_ref()).genes);
        println!("{path}: how much more each fires ahead than backing up, ours / real");
        for (class, _) in KNOWN {
            let f = all.iter().find(|f| f.class == class).unwrap();
            println!("{class:4} {:+.2} / {:+.2}", f.ours, f.real);
        }
        let (r, right, clear) = untaught(&all);
        println!("the {} classes never trained on: correlation {r:+.2}, right direction in {right} of the {clear} that clearly change\n", all.len() - KNOWN.len());
    }
}
