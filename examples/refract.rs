//! Why a second drop of repellent does less: a worm that crawls out through the first one, then meets a fresh one.
//! Puts back parts of its state from before the first drop, to see which one blocks it.
use worm::{brain::Anatomy, evolve::Genome, life::*, worm::Worm};
fn main() {
    let a = Anatomy::load();
    for path in std::env::args().skip(1) {
        let b = a.compile(&Genome::read(&a, path.as_ref()).genes);
        println!("{path}: share that back up at a second drop on the whole body");
        let ash = a.members("ASH");
        for name in ["brief first drop", "soaked in the first", "and chemicals reset", "and fatigue reset", "and levels reset", "and all three reset", "and ASH fatigue reset"] {
            let row: Vec<String> = [600, 900, 1200, 1600].iter().map(|&gap| {
                let (mut hit, mut none, mut taste) = (0.0, 0.0, 0.0);
                for s in 0..4 {
                    for second in [0.0f32, 1.0] {
                        let mut d = plate_of(false);
                        let mut w = Worm::new([0.0; LANES], [0.0; LANES], [0.0; LANES], &d, 900 + s);
                        let mut calm = None;
                        let mut back = [0u32; LANES];
                        for k in 0..1500 + gap + 400usize {
                            // As it falls off for a worm that crawls out at 0.23 mm/s, 2.5 s after the drop.
                            let fade = |from: usize| k.checked_sub(from).map_or(0.0f32, |t| {
                                let t = t as f32 / 100.0;
                                (-(0.23 * (t - 2.5).max(0.0)).powi(2) / 0.98).exp()
                            });
                            let one = if name.starts_with("brief") { (1500..1600).contains(&k) as u8 as f32 } else { fade(1500) };
                            d.drip = [[one.max(second * fade(1500 + gap)); LANES]; 2];
                            if k == 1499 { calm = Some(w.mind.clone()) }
                            if k == 1500 + gap {
                                let was = calm.as_ref().unwrap();
                                let all = name.contains("all three");
                                if all || name.contains("chemicals") { w.mind.chemical = was.chemical }
                                if all || name.contains("and fatigue") { w.mind.tired = was.tired.clone() }
                                if name.contains("ASH") { ash.iter().for_each(|&i| w.mind.tired[i] = was.tired[i]) }
                                if all || name.contains("levels") { (w.mind.level, w.mind.fire) = (was.level, was.fire) }
                            }
                            w.step(&b, &d);
                            if k >= 1500 + gap {
                                (0..LANES).for_each(|l| back[l] += (w.body.speed[l] < -0.05) as u32);
                                if second > 0.0 && k < 1600 + gap { taste += ash.iter().map(|&i| w.mind.fire[i].iter().sum::<f32>()).sum::<f32>() / (ash.len() * LANES * 400) as f32 }
                            }
                        }
                        let n = back.iter().filter(|&&x| x > 50).count() as f32 / (4 * LANES) as f32;
                        if second > 0.0 { hit += n } else { none += n }
                    }
                }
                format!("{:.0} s: {:3.0}% ({:.0}%) ASH {taste:.2}", gap as f32 / 100.0, 100.0 * hit, 100.0 * none)
            }).collect();
            println!("{name:>26}  {}", row.join("   "));
        }
    }
}
