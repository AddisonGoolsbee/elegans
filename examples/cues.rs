//! What sets off a retreat or a burst of speed: fading salt that stays low or comes back, and tail touches of
//! different lengths.
use worm::{brain::{Anatomy, Brain, DT}, evolve::Genome, life::*, worm::Worm};

const AT: usize = 1500;

/// Share of worms that back up for half a second within 6 s, and mean speed 0.5 to 1.5 s after next to before.
fn run(b: &Brain, salt: &dyn Fn(usize) -> f32, touch: usize) -> (f32, f32) {
    let (mut backed, mut ratio, mut n) = (0.0, 0.0, 0.0);
    for s in 0..4 {
        let at = AT + 45 * s;
        let mut d = plate_of(false);
        let mut w = Worm::new([0.0; LANES], [0.0; LANES], [0.0; LANES], &d, 7000 + s as u32);
        let mut film = vec![];
        for k in 0..at + 600 {
            d.salt_base = [salt(k.saturating_sub(at)); LANES];
            w.poke[1] = [if (at..at + touch).contains(&k) { 1.0 } else { 0.0 }; LANES];
            w.step(b, &d);
            film.push(w.body.speed);
        }
        for l in 0..LANES {
            let mean = |a: usize, b: usize| film[a..b].iter().map(|v| v[l]).sum::<f32>() / (b - a) as f32;
            backed += (film[at..].iter().filter(|v| v[l] < -0.05).count() > 50) as u8 as f32;
            ratio += mean(at + 50, at + 150) / mean(at - 400, at).max(0.05);
            n += 1.0;
        }
    }
    (backed / n, ratio / n)
}

fn main() {
    let a = Anatomy::load();
    for path in std::env::args().skip(1) {
        let b = a.compile(&Genome::read(&a, path.as_ref()).genes);
        println!("{path}");
        for rate in [0.05f32, 0.1, 0.2, 0.4, 0.6] {
            let fall = |k: usize| 30.0 * (-rate * k as f32 * DT).exp();
            let low = run(&b, &|k| fall(k.min(220)), 0).0;
            let back = run(&b, &|k| fall(if k < 220 { k } else { 440usize.saturating_sub(k) }), 0).0;
            let only_back = run(&b, &|k| if k == 0 { fall(220) } else { fall(220usize.saturating_sub(k)) }, 0).0;
            println!("  salt fades {rate:.2}/s for 2.2 s: back up {low:.2} when it stays low, {back:.2} when it returns, {only_back:.2} when it only rises");
        }
        for t in [0, 50, 100, 200, 350] {
            println!("  tail touched {:.1} s: {:.2} times as fast", t as f32 * DT, run(&b, &|_| 0.0, t).1);
        }
    }
}
