//! What a worm can still do when it makes none of one amine. Real ones still crawl normally without any of them.
use worm::{brain::Anatomy, evolve::Genome, exam::exam};

fn main() {
    let a = Anatomy::load();
    for path in std::env::args().skip(1) {
        let g = Genome::read(&a, path.as_ref()).genes;
        println!("{path}");
        for gone in [&[][..], &["dopamine"], &["serotonin"], &["octopamine"], &["tyramine", "octopamine"]] {
            let e = exam(&a, &a.without(&g, gone), 1);
            let skills: String = e.skills().iter().map(|(s, v)| format!("  {s} {:.0}%", 100.0 * v)).collect();
            println!("  no {:22} {:5.1} short {skills}", gone.join(" or "), e.shortfall());
        }
    }
}
