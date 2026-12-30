//! How often worms back up with no repellent anywhere, on a bare plate and with salt to find.
use worm::{brain::{Anatomy, DT}, evolve::Genome, life::*, worm::Worm};
fn main() {
    let a = Anatomy::load();
    for p in std::env::args().skip(1) {
        let b = a.compile(&Genome::read(&a, p.as_ref()).genes);
        for task in [Task::Bare, Task::Salt] {
            let (mut starts, mut back, mut minutes) = (0, 0.0, 0.0);
            for seed in 0..12 {
                let s = setup(2_100_000 + seed);
                let mut w = Worm::new([0.0; LANES], [0.0; LANES], s.heading, &s.dish, seed);
                let mut since = [0; LANES];
                for k in 0..12000 {
                    w.step(&b, &s.dish);
                    for l in (0..LANES).filter(|&l| k >= 300 && s.task(l) == task) {
                        since[l] = if w.body.speed[l] < -0.05 { since[l] + 1 } else { 0 };
                        starts += (since[l] == 50) as u32;
                        back += if since[l] > 0 { DT } else { 0.0 };
                        minutes += DT / 60.0;
                    }
                }
            }
            println!("{p} {task:?}: {:.2} reversals a minute, {:.1}% of the time backing up, over {minutes:.0} worm minutes", starts as f32 / minutes, back / 0.6 / minutes);
        }
    }
}
