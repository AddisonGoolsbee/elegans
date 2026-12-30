//! What worms do when touched for half a second: speed each second after, front and back, while
//! crawling and while backing up from repellent, and with the touch cells killed. Also a touch held for
//! 3.6 s while the nose stays in repellent.
use worm::{brain::{Anatomy, DT}, evolve::Genome, lab::class_members, life::*, worm::Worm};
fn main() {
    let a = Anatomy::load();
    for p in std::env::args().skip(1) {
        let b = a.compile(&Genome::read(&a, p.as_ref()).genes);
        for (name, side, nose, dead, held) in [
            ("back, nose still in repellent", Some(1), true, false, true), ("none, nose still in repellent", None, true, false, true),
            ("front", Some(0), false, false, false), ("front, cells killed", Some(0), false, true, false),
            ("back", Some(1), false, false, false), ("back, while backing up", Some(1), true, false, false),
            ("none, while backing up", None, true, false, false), ("back, while backing up, cells killed", Some(1), true, true, false),
        ] {
            let mut speed = [0.0f32; 10];
            let (mut backed, mut turned) = (0, 0.0);
            for seed in 0..4u32 {
                let mut d = plate_of(false);
                let mut w = Worm::new([0.0; LANES], [0.0; LANES], [0.0; LANES], &d, 700 + seed);
                if dead {
                    ["ALM", "AVM", "PLM"].iter().flat_map(|c| class_members(&a, c)).for_each(|i| w.mind.alive[i] = 0.0);
                }
                let at = 1500 + 23 * seed as usize;
                let mut back = [0.0f32; LANES];
                let mut facing = [0.0f32; LANES];
                for k in 0..at + 1000 {
                    d.drip[0] = [if nose && (at - 200..if held { at + 364 } else { at }).contains(&k) { 0.7 } else { 0.0 }; LANES];
                    w.poke = [[0.0; LANES]; 2];
                    if let Some(s) = side && (at..at + if held { 364 } else { 50 }).contains(&k) {
                        w.poke[s] = [1.0; LANES];
                    }
                    w.step(&b, &d);
                    let mean = |l: usize| w.body.angle.iter().map(|a| a[l]).sum::<f32>() / 25.0;
                    if (at - 182..at).contains(&k) { (0..LANES).for_each(|l| facing[l] -= mean(l) / 182.0) }
                    if k >= at + 818 { (0..LANES).for_each(|l| facing[l] += mean(l) / 182.0) }
                    if k >= at {
                        speed[(k - at) / 100] += w.body.speed.iter().sum::<f32>() / 6400.0;
                        (0..LANES).for_each(|l| back[l] += if w.body.speed[l] < -0.05 { DT } else { 0.0 });
                    }
                }
                backed += back.iter().filter(|t| **t > 0.5).count();
                turned += facing.iter().map(|f| f.abs().to_degrees() / 64.0).sum::<f32>();
            }
            println!("{p} {name:37} {backed:2} of 64 back up, turn {turned:3.0} deg, mm/s each second {}", speed.map(|s| format!("{s:6.2}")).concat());
        }
    }
}
